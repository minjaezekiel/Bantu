#pragma once
// ─────────────────────────────────────────────────────────────────────────────
//  names.hpp — variable names as integers.
//
//  THE MEASUREMENT. docs/interpreter-performance.md §4 recorded variable lookup
//  as the next thing to fix and set the condition: "only on a concrete measured
//  wall". A `sample` profile of `while ($i < $N) { $s = $s + $i; $i = $i + 1; }`
//  supplies it -- the single largest non-idle leaf in the whole interpreter is
//
//      std::__murmur2_or_cityhash<unsigned long, 64>::operator()
//
//  ahead of Value's copy constructor, ahead of evalNode, ahead of the allocator.
//  That is the interpreter hashing the characters of "i", "s" and "N", several
//  times per iteration, for the life of the program. An Environment is an
//  `unordered_map<std::string, Value>`, so every `$x` hashes a string, walks a
//  bucket chain and compares a string -- then repeats the whole thing in the
//  parent scope, and its parent, up to the global one.
//
//  THE FIX is the oldest one in the book: intern each name ONCE, to a dense
//  32-bit id, and let scopes compare integers. A name is interned when the
//  parser builds the node that mentions it, so by the time the program runs
//  there is nothing left to hash -- a lookup compares `uint32_t`s in a packed
//  array, which fits sixteen to a cache line where the map's nodes fit one.
//
//  WHY NOT lexical addressing -- resolving a name to (depth, slot) at parse
//  time and indexing a vector with no search at all? It is faster still, and it
//  is what a bytecode VM would do. It is also a change to what scoping MEANS:
//  Bantu lets a name appear at runtime that the parser never saw (`include`
//  publishes a module's bindings into a scope, sua defines per-request
//  variables, and a native package registers builtins into the global scope
//  after parsing is finished), so a parse-time slot number cannot be complete.
//  Interning is the part of that idea that is true regardless of when a binding
//  appears, and it leaves the door open: a later phase can add slot numbers for
//  the names it CAN see and fall back to the id search for the rest.
//
//  THREADING. sua runs each connection on its own thread and a Bantu handler
//  there can call `define()` with a name no parser ever saw, so interning has
//  to be safe from several threads. It takes a mutex. That is free in practice
//  because interning does not happen on the hot path at all -- the hot path
//  reads an id the parser already stored in the node -- and a lock around a
//  cold table is a better trade than a lock-free structure nobody can review.
// ─────────────────────────────────────────────────────────────────────────────

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

namespace bantu_names {

using NameId = uint32_t;

// 0 is never a real name, so a node whose id is still 0 has not been interned
// and a slot array can use it as "empty" without a second flag.
inline constexpr NameId kUnresolved = 0;

struct Table {
    std::mutex mu;
    // The key strings live in the map and never move, so the deque can hold
    // pointers into them. A deque, not a vector, because push_back on a deque
    // does not move the elements already in it.
    std::unordered_map<std::string, NameId> ids;
    std::deque<const std::string*> names{nullptr};   // index 0 unused
};

inline Table& table() { static Table t; return t; }

// The id for a name, creating it if this is the first time the name is seen.
// Stable for the life of the process: ids are never reused or renumbered.
inline NameId intern(const std::string& s) {
    Table& t = table();
    std::lock_guard<std::mutex> lock(t.mu);
    auto it = t.ids.find(s);
    if (it != t.ids.end()) return it->second;
    const NameId id = static_cast<NameId>(t.names.size());
    auto ins = t.ids.emplace(s, id).first;
    t.names.push_back(&ins->first);
    return id;
}

// The name behind an id. Cold: error messages, and iterating a scope to build
// a module namespace. Returns a reference to a string that outlives the call.
inline const std::string& nameOf(NameId id) {
    Table& t = table();
    std::lock_guard<std::mutex> lock(t.mu);
    static const std::string empty;
    if (id == kUnresolved || id >= t.names.size()) return empty;
    return *t.names[id];
}

}  // namespace bantu_names
