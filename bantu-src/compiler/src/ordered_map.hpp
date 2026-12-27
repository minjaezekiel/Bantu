#pragma once
// ════════════════════════════════════════════════════════════════════════════
//  ordered_map.hpp — a string-keyed map that iterates in INSERTION order.
//
//  Bantu objects were `std::unordered_map<std::string, Value>`, so iterating a
//  dict yielded hash order -- which is not insertion order, and worse, is not
//  the SAME order on every platform. The same program printed:
//
//      {"k":1,"v":2,"w":3,"alpha":4,"beta":5}
//    macOS   (libc++)     -> [k, v, alpha, w, beta]
//    Linux   (libstdc++)  -> [beta, w, v, alpha, k]
//
//  That silently made platform-dependent: json.stringify() key order, every
//  JSON API response body, CSV column order, and arctic DataFrame columns --
//  a DataFrame built as {"k":…, "v":…} reported its columns as [v, k] on Linux
//  and [k, v] on macOS. It is what made tests/arctic_api_test.b fail on Linux
//  and pass on macOS, which is how it was finally noticed.
//
//  Every mainstream language settled this the same way: Python dicts have been
//  insertion-ordered since 3.7, JavaScript objects since ES2015, Ruby hashes
//  since 1.9. Bantu now matches, and matches itself across platforms.
//
//  Implementation: a vector of entries in insertion order, plus a hash index
//  from key to position -- BUT ONLY ONCE THE MAP IS BIG ENOUGH TO EARN ONE.
//  Iteration is a contiguous walk, which is friendlier to the cache than
//  chasing an unordered_map's buckets. Erase is O(n) because it has to close
//  the gap and reindex -- deliberate, since dict deletion is rare and order
//  must survive it.
//
//  WHY THE INDEX IS LAZY. Keeping it from the first key cost an
//  unordered_map node allocation and a second copy of the key string on every
//  insertion, and a hash of the key on every lookup. Measured on this machine
//  (benchmarks/dictcost.b, 100,000 iterations): a dict literal cost ~0.55 us
//  PER KEY -- more than a whole interpreted function call at 0.49 us -- so an
//  eight-key dict cost 4.47 us to build. Bantu dicts are overwhelmingly small:
//  a protobuf cursor is three keys, an ONNX node is eight, a sua request
//  object a handful. Below the threshold a linear scan over a contiguous
//  vector beats hashing, and it allocates nothing.
//
//  The index is built the moment the map crosses kIndexAbove and maintained
//  from then on, so a genuinely large dict -- a word-frequency table, a JSON
//  document's string pool -- keeps O(1) lookup. A map erased back down to a
//  small size drops it again.
// ════════════════════════════════════════════════════════════════════════════

#include "gc.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// `Value` is incomplete where ObjectMap is declared (see the note in
// types.hpp), so this template must not require T to be complete at
// declaration time. std::vector permits that; the members are only
// instantiated once T is complete.
// Tracked by the cycle collector: a dict entry holding the dict itself
// ($d["self"] = $d, or two dicts pointing at each other) is a cycle reference
// counting cannot free. Deriving here rather than at the ObjectMap alias keeps
// it in one place; ObjectMap is the only instantiation. See gc.hpp.
template <typename T>
class BantuOrderedMap : public bantu_gc::Tracked<bantu_gc::Kind::Dict>,
                        public std::enable_shared_from_this<BantuOrderedMap<T>> {
public:
    using value_type     = std::pair<std::string, T>;
    using storage        = std::vector<value_type>;
    using iterator       = typename storage::iterator;
    using const_iterator = typename storage::const_iterator;
    using size_type      = std::size_t;
    using mapped_type    = T;
    using key_type       = std::string;

    iterator       begin()        { return items_.begin(); }
    iterator       end()          { return items_.end(); }
    const_iterator begin()  const { return items_.begin(); }
    const_iterator end()    const { return items_.end(); }
    const_iterator cbegin() const { return items_.begin(); }
    const_iterator cend()   const { return items_.end(); }

    bool      empty() const { return items_.empty(); }
    size_type size()  const { return items_.size(); }

    void clear() { items_.clear(); index_.clear(); }

    // A dict literal knows how many keys it has before it builds any of them,
    // so it can say so and skip the vector's regrowth (1, 2, 4, 8 ... each
    // copying every entry built so far).
    void reserve(size_type n) { items_.reserve(n); }

    // Inserts at the END when the key is new, which is what makes iteration
    // insertion-ordered. An existing key keeps its original position.
    T& operator[](const std::string& key) {
        size_type p = findPos(key);
        if (p != kNone) return items_[p].second;
        items_.emplace_back(key, T());
        noteInsert();
        return items_.back().second;
    }

    iterator find(const std::string& key) {
        size_type p = findPos(key);
        return (p == kNone) ? items_.end() : items_.begin() + (std::ptrdiff_t)p;
    }
    const_iterator find(const std::string& key) const {
        size_type p = findPos(key);
        return (p == kNone) ? items_.end() : items_.begin() + (std::ptrdiff_t)p;
    }

    size_type count(const std::string& key) const { return findPos(key) == kNone ? 0 : 1; }

    T& at(const std::string& key) {
        size_type p = findPos(key);
        if (p == kNone) throw std::out_of_range("BantuOrderedMap::at: " + key);
        return items_[p].second;
    }
    const T& at(const std::string& key) const {
        size_type p = findPos(key);
        if (p == kNone) throw std::out_of_range("BantuOrderedMap::at: " + key);
        return items_[p].second;
    }

    // Returns {iterator, inserted}; an existing key is left untouched, matching
    // std::unordered_map::insert / emplace.
    std::pair<iterator, bool> insert(const value_type& kv) {
        size_type p = findPos(kv.first);
        if (p != kNone) return { items_.begin() + (std::ptrdiff_t)p, false };
        items_.push_back(kv);
        noteInsert();
        return { items_.end() - 1, true };
    }
    template <typename... Args>
    std::pair<iterator, bool> emplace(Args&&... args) {
        return insert(value_type(std::forward<Args>(args)...));
    }

    size_type erase(const std::string& key) {
        auto it = index_.find(key);
        if (it == index_.end()) return 0;
        items_.erase(items_.begin() + (std::ptrdiff_t)it->second);
        reindex();
        return 1;
    }
    iterator erase(const_iterator pos) {
        std::ptrdiff_t at = pos - items_.cbegin();
        auto next = items_.erase(items_.begin() + at);
        reindex();
        return next;
    }

    bool operator==(const BantuOrderedMap& o) const { return items_ == o.items_; }
    bool operator!=(const BantuOrderedMap& o) const { return !(*this == o); }

private:
    // Past this many entries the hash index earns its allocation; at or below
    // it, a linear scan over a contiguous vector is faster and allocates
    // nothing. See the note at the top of this file for the measurement.
    //
    // WHY 16. The threshold does not remove the cliff, it moves it: the map
    // that crosses it pays the index for every key it already has, at once.
    // So it is placed where the linear scan it replaces is still cheaper than
    // the interpreter overhead around it. A read of a dict field costs ~0.68
    // us whatever the map's form (measured both ways); a scan of sixteen short
    // keys is ~0.13 us, a fifth of that, and invisible. Sixteen also covers
    // the sizes real Bantu dicts come in -- a sua request or response, a
    // fitted bkit estimator's state, an ONNX node at eight -- where eight left
    // a 3.5x cliff one key past the common case.
    static constexpr size_type kIndexAbove = 16;
    static constexpr size_type kNone = static_cast<size_type>(-1);

    // The one lookup path. `index_` is empty exactly when the map is in its
    // small form, so emptiness is the flag -- no separate bool to keep in
    // step with it.
    size_type findPos(const std::string& key) const {
        if (index_.empty()) {
            for (size_type i = 0; i < items_.size(); i++)
                if (items_[i].first == key) return i;
            return kNone;
        }
        auto it = index_.find(key);
        return (it == index_.end()) ? kNone : it->second;
    }

    // Called after an entry has been appended.
    void noteInsert() {
        if (!index_.empty()) { index_.emplace(items_.back().first, items_.size() - 1); return; }
        if (items_.size() > kIndexAbove) reindex();
    }

    // Positions shift when an entry is removed, so the index is rebuilt whole.
    // O(n), and only on erase and on crossing the threshold. Below the
    // threshold this DROPS the index rather than rebuilding it, which is how a
    // map erased back down to a small size returns to the cheap form.
    void reindex() {
        index_.clear();
        if (items_.size() <= kIndexAbove) return;
        index_.reserve(items_.size());
        for (std::size_t i = 0; i < items_.size(); i++) index_.emplace(items_[i].first, i);
    }

    storage items_;
    std::unordered_map<std::string, std::size_t> index_;
};
