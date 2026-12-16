#pragma once
/**
 * Bantu Language - Variable Environment (Scope Chain)
 */

#include "types.hpp"
#include "gc.hpp"
#include "names.hpp"
#include <memory>
#include <unordered_map>
#include <unordered_set>

// Tracked by the cycle collector. A scope and a function defined in it refer
// to each other by construction -- evalFuncDecl stores the function into the
// very scope it closes over -- so every nested `def` leaked its whole call
// frame before this. See gc.hpp.
class Environment : public bantu_gc::Tracked<bantu_gc::Kind::Env>,
                    public std::enable_shared_from_this<Environment> {
public:
    using NameId = bantu_names::NameId;

    // ── Keyed by interned id, not by string ─────────────────────────────
    //
    // This map was `unordered_map<std::string, Value>`, and a `sample` profile
    // of a bare arithmetic loop put `std::__murmur2_or_cityhash` at the top of
    // the whole interpreter -- ahead of Value's copy constructor, ahead of
    // evalNode, ahead of the allocator. That is the cost of hashing the
    // characters of "i" and "s" several times per iteration, then comparing
    // the strings again on the bucket hit, then doing it all over in the
    // parent scope and its parent. docs/interpreter-performance.md §4 named
    // this as the next phase and set the condition "only on a concrete
    // measured wall"; that profile is the wall.
    //
    // A NameId is a dense uint32 handed out once, by the parser, for each
    // distinct name (names.hpp). libc++'s std::hash<uint32_t> is the identity
    // function, so a lookup now costs a mask and a pointer chase, and the
    // comparison on the hit is an integer compare rather than a memcmp.
    //
    // STILL A NODE-BASED MAP, deliberately. A flat array of ids beside a flat
    // array of Values would be faster again, and it is the obvious next step
    // -- but unordered_map keeps references to its elements valid across an
    // insertion, and the evaluator relies on that: existingAssignSlot() and
    // resolveLValue() hand out a `Value*` into this container and write
    // through it. A vector would invalidate those pointers the next time a
    // binding appeared, which is the kind of defect that reproduces once a
    // month. Removing the string hash was the measured win; changing the
    // container's aliasing guarantees is a separate change needing its own
    // measurement, and §7.5 records it.
    std::unordered_map<NameId, Value> variables;
    std::unordered_set<NameId> constNames;  // names declared `const` in THIS scope
    std::shared_ptr<Environment> parent;
    // Marks a function-call scope (or the global root). Plain-variable assignment
    // (`$x = v`) resolves only up to and including the nearest such boundary; it
    // never reaches past it into the caller/closure. This gives functions proper
    // LOCAL variables (Python-style) so a callee reusing a caller's variable name
    // — e.g. a loop counter `$i` — cannot clobber the caller's binding. Reads
    // (`get`) still fall through all scopes, so functions can read globals.
    bool functionScope = false;

    explicit Environment(std::shared_ptr<Environment> parentEnv = nullptr)
        : parent(std::move(parentEnv)) {}

    // Make this scope empty again and re-parent it, so a loop can keep ONE
    // body scope instead of heap-allocating a fresh one per iteration.
    //
    // A loop body is a scope because a declaration inside it must not survive
    // the iteration, and because a closure made there must capture bindings
    // distinct from the next iteration's. Allocating for that cost
    // `allocate_shared<Environment>` 7.6% of the profile on a bare arithmetic
    // loop -- a control block, two containers and a GC registration, per turn
    // of a loop whose body declares nothing at all.
    //
    // Reuse is only correct when nothing else kept a reference, and the caller
    // proves that with use_count() == 1 before calling this: a closure, an
    // object or a bound method that captured the scope raises the count, and
    // the caller then allocates as it always did. Reuse is in fact SAFER than
    // what it replaces, because the old code destroyed the scope at the end of
    // every iteration, so any raw Environment* that outlived it dangled; this
    // keeps the object alive and only empties it.
    //
    // clear() keeps both containers' buckets, so after the first iteration a
    // loop body allocates nothing for its scope at all.
    void resetScope(const std::shared_ptr<Environment>& parentEnv) {
        if (!variables.empty())  variables.clear();
        if (!constNames.empty()) constNames.clear();
        parent = parentEnv;
        functionScope = false;
    }

    // ── The method pairs ────────────────────────────────────────────────
    //
    // Each operation comes in two forms. The *Id form is what the evaluator
    // calls on the hot path: the parser has already interned the name into the
    // AST node, so no hashing of characters happens at run time at all. The
    // string form interns and delegates, which costs exactly what the old code
    // cost, and is what the ~200 native-builtin registration sites and any
    // runtime-constructed name keep using. Neither form can drift from the
    // other, because there is only one implementation.

    // define() creates/overwrites a binding in this scope. When isConst is true
    // the binding becomes final — a later assignment to it raises an error
    // (like Java's `final`; the referenced object may still be mutated).
    void defineId(NameId id, const Value& value, bool isConst = false) {
        variables[id] = value;
        if (isConst) constNames.insert(id);
    }
    void define(const std::string& name, const Value& value, bool isConst = false) {
        defineId(bantu_names::intern(name), value, isConst);
    }

    // Returns a POINTER rather than a copy. `Value get()` returned by value,
    // and a Value is 208 bytes holding a std::string, a std::vector, a
    // std::function and four shared_ptrs -- so reading `$x` copied all of that
    // and ran four atomic increments, to look at a number. Every caller either
    // wanted a reference or was about to copy anyway.
    Value* findId(NameId id) {
        for (Environment* e = this; e; e = e->parent.get()) {
            auto it = e->variables.find(id);
            if (it != e->variables.end()) return &it->second;
        }
        return nullptr;
    }

    Value get(const std::string& name) {
        if (Value* v = findId(bantu_names::intern(name))) return *v;
        ErrorHandler::throwReferenceError(ErrorHandler::undefinedName(name));
        return Value();
    }

    // The slot `assign()` would write to -- but only if it ALREADY exists
    // within the window assign() searches, which is this scope up to and
    // including the nearest function boundary. Never creates a binding, and
    // refuses a const so the caller falls back and assign() raises as usual.
    //
    // Exists so that `$s = $s + …` can append into the string in place without
    // guessing where assign() would have put the result. Resolving it any other
    // way would be subtly wrong: findId() walks the WHOLE chain, so inside a
    // function it would find and mutate a global that assign() would instead
    // have shadowed with a new local.
    Value* existingAssignSlotId(NameId id) {
        Environment* e = this;
        while (true) {
            auto it = e->variables.find(id);
            if (it != e->variables.end())
                return e->constNames.count(id) ? nullptr : &it->second;
            if (e->functionScope || !e->parent) return nullptr;
            e = e->parent.get();
        }
    }
    Value* existingAssignSlot(const std::string& name) {
        return existingAssignSlotId(bantu_names::intern(name));
    }

    // Like getRef, but reports a missing name instead of raising. One walk of
    // the scope chain answers both "is it there?" and "where is it?" —
    // has() followed by getRef() walks it twice, which is measurable on a path
    // as hot as `$a[$i]`.
    Value* tryGetRefId(NameId id) { return findId(id); }
    Value* tryGetRef(const std::string& name) { return findId(bantu_names::intern(name)); }

    Value& getRefId(NameId id) {
        if (Value* v = findId(id)) return *v;
        ErrorHandler::throwReferenceError(ErrorHandler::undefinedName(bantu_names::nameOf(id)));
        static Value dead;
        return dead;
    }
    Value& getRef(const std::string& name) {
        if (Value* v = findId(bantu_names::intern(name))) return *v;
        ErrorHandler::throwReferenceError(ErrorHandler::undefinedName(name));
        static Value dead;
        return dead;
    }

    // set() updates the nearest existing binding anywhere up the chain, and
    // refuses a const one. The const check is NOT optional: dropping it while
    // rewriting this to walk with a loop instead of recursion would have made
    // `const` silently assignable through this path, which is exactly the kind
    // of thing a mechanical rewrite loses and a diff review catches.
    void setId(NameId id, const Value& value) {
        for (Environment* e = this; e; e = e->parent.get()) {
            auto it = e->variables.find(id);
            if (it != e->variables.end()) {
                if (e->constNames.count(id)) {
                    ErrorHandler::throwError("Cannot reassign constant '" + bantu_names::nameOf(id) + "'",
                                             0, 0, ErrorHandler::TYPE_ERROR);
                }
                it->second = value;
                return;
            }
        }
        ErrorHandler::throwReferenceError(ErrorHandler::undefinedName(bantu_names::nameOf(id)));
    }
    void set(const std::string& name, const Value& value) {
        setId(bantu_names::intern(name), value);
    }

    bool hasId(NameId id) const {
        for (const Environment* e = this; e; e = e->parent.get())
            if (e->variables.count(id)) return true;
        return false;
    }
    bool has(const std::string& name) const { return hasId(bantu_names::intern(name)); }

    // assign() implements `$x = value`. It updates the nearest existing binding
    // found from this scope up to AND INCLUDING the enclosing function boundary;
    // if none exists in that range, it creates the binding at the function
    // boundary (a function-local). It never climbs past a functionScope env, so
    // assignment cannot mutate a caller's or a closure's/global's variable of the
    // same name. (Field/index assignment on shared dicts is unaffected — that
    // mutates the object, not a variable binding.)
    void assignId(NameId id, const Value& value) {
        Environment* e = this;
        while (true) {
            auto it = e->variables.find(id);
            if (it != e->variables.end()) {
                if (e->constNames.count(id)) {
                    ErrorHandler::throwError("Cannot reassign constant '" + bantu_names::nameOf(id) + "'",
                                             0, 0, ErrorHandler::TYPE_ERROR);
                }
                it->second = value;
                return;
            }
            // Not found in this scope. Stop at the function boundary (or the
            // global root) and define the variable there as a local.
            if (e->functionScope || !e->parent) {
                e->variables[id] = value;
                return;
            }
            e = e->parent.get();
        }
    }
    void assign(const std::string& name, const Value& value) {
        assignId(bantu_names::intern(name), value);
    }

    // Iterate this scope's OWN bindings as (name, value). The only callers are
    // cold: the cycle collector walking edges, and the code that turns an
    // included module's scope into a namespace object.
    template <class F>
    void forEachOwn(F&& f) {
        for (auto& kv : variables) f(bantu_names::nameOf(kv.first), kv.second);
    }
};
