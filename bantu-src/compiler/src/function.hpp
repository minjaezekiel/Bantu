#pragma once
/**
 * Bantu Language - Function Object
 */

#include "types.hpp"
#include "ast.hpp"
#include "environment.hpp"
#include "gc.hpp"
#include "names.hpp"
#include <memory>
#include <vector>
#include <string>

// Tracked by the cycle collector: `closure` is the edge that closes a cycle
// between a scope and the function named in it, and between an instance and a
// method bound to it. See gc.hpp.
class BantuFunction : public bantu_gc::Tracked<bantu_gc::Kind::Func>,
                      public std::enable_shared_from_this<BantuFunction> {
public:
    std::string name;
    std::vector<std::string> params;
    // The same parameter names as interned ids, so binding an argument at call
    // time is a map insert on a uint32 rather than a string hash per parameter.
    // Built once, here, because a function is constructed far less often than
    // it is called. See names.hpp.
    std::vector<bantu_names::NameId> paramIds;
    std::vector<std::shared_ptr<ASTNode>> body;
    std::shared_ptr<Environment> closure;

    BantuFunction(const std::string& n, std::vector<std::string> p,
                  std::vector<std::shared_ptr<ASTNode>> b,
                  std::shared_ptr<Environment> env)
        : name(n), params(std::move(p)), body(std::move(b)), closure(std::move(env)) {
        paramIds.reserve(params.size());
        for (const std::string& q : params) paramIds.push_back(bantu_names::intern(q));
    }

    size_t arity() const { return params.size(); }
};
