#define _CRT_SECURE_NO_WARNINGS
#include <bits/stdc++.h>
using namespace std;

#if defined(__AVX2__) || defined(_M_AVX2)
#define HAVE_AVX2 1
#include <immintrin.h>
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#define HAVE_SSE2 1
#include <emmintrin.h>
#endif
#include <chrono>

using i64 = long long;

namespace IO {
    static const int N = 1 << 20;
    static char ib[N], *ip = ib, *ie = ib;
    static char ob[N];
    static int op = 0, pb = -1;

    inline int rc() {
        if (pb >= 0) {
            int c = pb;
            pb = -1;
            return c;
        }
        if (ip >= ie) {
            ie = ib + fread(ib, 1, N, stdin);
            ip = ib;
            if (ip >= ie) return EOF;
        }
        return (unsigned char)*ip++;
    }

    inline void pushback(int c) { pb = c; }

    inline int ri() {
        int c = rc();
        while (c <= ' ' && c != EOF) c = rc();
        int s = 1;
        if (c == '-') {
            s = -1;
            c = rc();
        }
        int v = 0;
        while (c >= '0' && c <= '9') {
            v = v * 10 + (c - '0');
            c = rc();
        }
        return s * v;
    }

    inline void rt(char* s) {
        int c = rc();
        while (c <= ' ' && c != EOF) c = rc();
        int n = 0;
        while (c > ' ' && c != EOF) {
            s[n++] = (char)c;
            c = rc();
        }
        s[n] = 0;
    }

    inline void fl() {
        if (op) {
            fwrite(ob, 1, op, stdout);
            op = 0;
        }
    }

    inline void wc(char c) {
        if (op == N) fl();
        ob[op++] = c;
    }

    inline void ws(const char* s) {
        while (*s) wc(*s++);
    }

    inline void wi(int x) {
        if (x == 0) {
            wc('0');
            return;
        }
        char s[12];
        int n = 0;
        while (x) {
            s[n++] = (char)('0' + x % 10);
            x /= 10;
        }
        while (n--) wc(s[n]);
    }
}

static inline i64 dot4(const int16_t* __restrict a, const int16_t* __restrict b, int d) {
    int i = 0;
#if defined(HAVE_AVX2)
    __m256i s0 = _mm256_setzero_si256();
    __m256i s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256();
    __m256i s3 = _mm256_setzero_si256();
    for (; i + 64 <= d; i += 64) {
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(
            _mm256_loadu_si256((const __m256i*)(a + i)),
            _mm256_loadu_si256((const __m256i*)(b + i))));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(
            _mm256_loadu_si256((const __m256i*)(a + i + 16)),
            _mm256_loadu_si256((const __m256i*)(b + i + 16))));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(
            _mm256_loadu_si256((const __m256i*)(a + i + 32)),
            _mm256_loadu_si256((const __m256i*)(b + i + 32))));
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(
            _mm256_loadu_si256((const __m256i*)(a + i + 48)),
            _mm256_loadu_si256((const __m256i*)(b + i + 48))));
    }
    s0 = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
    __m128i lo = _mm256_castsi256_si128(s0);
    __m128i hi = _mm256_extracti128_si256(s0, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    alignas(16) int32_t p[4];
    _mm_store_si128((__m128i*)p, s);
    i64 r = (i64)p[0] + p[1] + p[2] + p[3];
#elif defined(HAVE_SSE2)
    __m128i s0 = _mm_setzero_si128();
    __m128i s1 = _mm_setzero_si128();
    __m128i s2 = _mm_setzero_si128();
    __m128i s3 = _mm_setzero_si128();
    for (; i + 32 <= d; i += 32) {
        s0 = _mm_add_epi32(s0, _mm_madd_epi16(
            _mm_loadu_si128((const __m128i*)(a + i)),
            _mm_loadu_si128((const __m128i*)(b + i))));
        s1 = _mm_add_epi32(s1, _mm_madd_epi16(
            _mm_loadu_si128((const __m128i*)(a + i + 8)),
            _mm_loadu_si128((const __m128i*)(b + i + 8))));
        s2 = _mm_add_epi32(s2, _mm_madd_epi16(
            _mm_loadu_si128((const __m128i*)(a + i + 16)),
            _mm_loadu_si128((const __m128i*)(b + i + 16))));
        s3 = _mm_add_epi32(s3, _mm_madd_epi16(
            _mm_loadu_si128((const __m128i*)(a + i + 24)),
            _mm_loadu_si128((const __m128i*)(b + i + 24))));
    }
    __m128i s = _mm_add_epi32(_mm_add_epi32(s0, s1), _mm_add_epi32(s2, s3));
    alignas(16) int32_t p[4];
    _mm_store_si128((__m128i*)p, s);
    i64 r = (i64)p[0] + p[1] + p[2] + p[3];
#else
    i64 r = 0;
#endif
    for (; i < d; ++i) r += (i64)a[i] * b[i];
    return r;
}

static inline bool worse_key(i64 ak, int ai, i64 bk, int bi) {
    return ak > bk || (ak == bk && ai > bi);
}

static inline void heap_build(i64* hk, int* hi, int k) {
    for (int p = k / 2 - 1; p >= 0; --p) {
        int cur = p;
        while (true) {
            int x = cur, l = cur * 2 + 1, r = l + 1;
            if (l < k && worse_key(hk[l], hi[l], hk[x], hi[x])) x = l;
            if (r < k && worse_key(hk[r], hi[r], hk[x], hi[x])) x = r;
            if (x == cur) break;
            swap(hk[x], hk[cur]);
            swap(hi[x], hi[cur]);
            cur = x;
        }
    }
}

static inline void heap_replace(i64* hk, int* hi, int k, i64 key, int uid) {
    hk[0] = key;
    hi[0] = uid;
    int cur = 0;
    while (true) {
        int x = cur, l = cur * 2 + 1, r = l + 1;
        if (l < k && worse_key(hk[l], hi[l], hk[x], hi[x])) x = l;
        if (r < k && worse_key(hk[r], hi[r], hk[x], hi[x])) x = r;
        if (x == cur) break;
        swap(hk[x], hk[cur]);
        swap(hi[x], hi[cur]);
        cur = x;
    }
}

struct FlatVDB {
    int d, n;
    int16_t* vec;
    int* id;
    i64* norm;
    unordered_map<int, int> pos;

    FlatVDB(int dim, int cap) : d(dim), n(0) {
        vec = new int16_t[(i64)cap * dim];
        id = new int[cap];
        norm = new i64[cap];
        pos.reserve((size_t)cap * 2);
        pos.max_load_factor(0.7f);
    }

    ~FlatVDB() {
        delete[] vec;
        delete[] id;
        delete[] norm;
    }

    void add(int uid, const int* v) {
        int p = n++;
        int16_t* dst = vec + (i64)p * d;
        i64 s = 0;
        for (int i = 0; i < d; ++i) {
            dst[i] = (int16_t)v[i];
            s += (i64)v[i] * v[i];
        }
        id[p] = uid;
        norm[p] = s;
        pos[uid] = p;
    }

    void remove(int uid) {
        auto it = pos.find(uid);
        if (it == pos.end()) return;
        int p = it->second;
        int last = --n;
        if (p != last) {
            memcpy(vec + (i64)p * d, vec + (i64)last * d, (size_t)d * sizeof(int16_t));
            id[p] = id[last];
            norm[p] = norm[last];
            pos[id[p]] = p;
        }
        pos.erase(it);
    }

    void query_collect(int type, int K, const int* qv, vector<int>& out) const {
        out.clear();
        if (n == 0) return;
        int k = min(K, n);
        int16_t q16[128];
        i64 qn = 0;
        for (int i = 0; i < d; ++i) {
            q16[i] = (int16_t)qv[i];
            if (type == 0) qn += (i64)qv[i] * qv[i];
        }

        if (k == 1) {
            const int16_t* vp = vec;
            i64 best_key = (type == 0) ? qn + norm[0] - (dot4(vp, q16, d) << 1) : -dot4(vp, q16, d);
            int best_id = id[0];
            vp += d;
            for (int i = 1; i < n; ++i, vp += d) {
                i64 ip = dot4(vp, q16, d);
                i64 key = (type == 0) ? qn + norm[i] - (ip << 1) : -ip;
                int uid = id[i];
                if (key < best_key || (key == best_key && uid < best_id)) {
                    best_key = key;
                    best_id = uid;
                }
            }
            out.push_back(best_id);
            return;
        }

        i64 hk[100];
        int hi[100];
        const int16_t* vp = vec;
        for (int i = 0; i < k; ++i, vp += d) {
            i64 ip = dot4(vp, q16, d);
            hk[i] = (type == 0) ? qn + norm[i] - (ip << 1) : -ip;
            hi[i] = id[i];
        }
        heap_build(hk, hi, k);
        for (int i = k; i < n; ++i, vp += d) {
            i64 ip = dot4(vp, q16, d);
            i64 key = (type == 0) ? qn + norm[i] - (ip << 1) : -ip;
            int uid = id[i];
            if (key < hk[0] || (key == hk[0] && uid < hi[0])) heap_replace(hk, hi, k, key, uid);
        }
        for (int i = 0; i < k; ++i) {
            int best = i;
            for (int j = i + 1; j < k; ++j)
                if (hk[j] < hk[best] || (hk[j] == hk[best] && hi[j] < hi[best])) best = j;
            swap(hk[i], hk[best]);
            swap(hi[i], hi[best]);
        }
        out.reserve(k);
        for (int i = 0; i < k; ++i) out.push_back(hi[i]);
    }

    void query_output(int type, int K, const int* qv) const {
        if (n == 0) {
            IO::ws("EMPTY\n");
            return;
        }
        int k = min(K, n);
        int16_t q16[128];
        i64 qn = 0;
        for (int i = 0; i < d; ++i) {
            q16[i] = (int16_t)qv[i];
            if (type == 0) qn += (i64)qv[i] * qv[i];
        }

        if (k == 1) {
            const int16_t* vp = vec;
            i64 best_key = (type == 0) ? qn + norm[0] - (dot4(vp, q16, d) << 1) : -dot4(vp, q16, d);
            int best_id = id[0];
            vp += d;
            for (int i = 1; i < n; ++i, vp += d) {
                i64 ip = dot4(vp, q16, d);
                i64 key = (type == 0) ? qn + norm[i] - (ip << 1) : -ip;
                int uid = id[i];
                if (key < best_key || (key == best_key && uid < best_id)) {
                    best_key = key;
                    best_id = uid;
                }
            }
            IO::wi(best_id);
            IO::wc('\n');
            return;
        }

        i64 hk[100];
        int hi[100];
        const int16_t* vp = vec;
        for (int i = 0; i < k; ++i, vp += d) {
            i64 ip = dot4(vp, q16, d);
            hk[i] = (type == 0) ? qn + norm[i] - (ip << 1) : -ip;
            hi[i] = id[i];
        }
        heap_build(hk, hi, k);
        for (int i = k; i < n; ++i, vp += d) {
            i64 ip = dot4(vp, q16, d);
            i64 key = (type == 0) ? qn + norm[i] - (ip << 1) : -ip;
            int uid = id[i];
            if (key < hk[0] || (key == hk[0] && uid < hi[0])) heap_replace(hk, hi, k, key, uid);
        }
        for (int i = 0; i < k; ++i) {
            int best = i;
            for (int j = i + 1; j < k; ++j)
                if (hk[j] < hk[best] || (hk[j] == hk[best] && hi[j] < hi[best])) best = j;
            swap(hk[i], hk[best]);
            swap(hi[i], hi[best]);
        }
        for (int i = 0; i < k; ++i) {
            if (i) IO::wc(' ');
            IO::wi(hi[i]);
        }
        IO::wc('\n');
    }

    void query_batch_output(int B, const int* type, const int* K, const int* qv) const {
        if (n == 0) {
            for (int b = 0; b < B; ++b) IO::ws("EMPTY\n");
            return;
        }

        int16_t q16[64][128];
        i64 qn[64];
        int kk[64];
        for (int b = 0; b < B; ++b) {
            qn[b] = 0;
            const int* src = qv + b * d;
            for (int i = 0; i < d; ++i) {
                q16[b][i] = (int16_t)src[i];
                if (type[b] == 0) qn[b] += (i64)src[i] * src[i];
            }
            kk[b] = min(K[b], n);
        }

        i64 hk[64][100];
        int hi[64][100];
        int fill[64] = {};
        const int16_t* vp = vec;
        for (int i = 0; i < n; ++i, vp += d) {
            int uid = id[i];
            i64 ip[64];
            for (int b = 0; b < B; ++b) ip[b] = dot4(vp, q16[b], d);
            for (int b = 0; b < B; ++b) {
                i64 key = (type[b] == 0) ? qn[b] + norm[i] - (ip[b] << 1) : -ip[b];
                int k = kk[b];
                if (fill[b] < k) {
                    hk[b][fill[b]] = key;
                    hi[b][fill[b]] = uid;
                    if (++fill[b] == k) heap_build(hk[b], hi[b], k);
                } else if (key < hk[b][0] || (key == hk[b][0] && uid < hi[b][0])) {
                    heap_replace(hk[b], hi[b], k, key, uid);
                }
            }
        }

        for (int b = 0; b < B; ++b) {
            int k = kk[b];
            for (int i = 0; i < k; ++i) {
                int best = i;
                for (int j = i + 1; j < k; ++j)
                    if (hk[b][j] < hk[b][best] || (hk[b][j] == hk[b][best] && hi[b][j] < hi[b][best])) best = j;
                swap(hk[b][i], hk[b][best]);
                swap(hi[b][i], hi[b][best]);
            }
            for (int i = 0; i < k; ++i) {
                if (i) IO::wc(' ');
                IO::wi(hi[b][i]);
            }
            IO::wc('\n');
        }
    }
};

struct KDTree {
    static constexpr double ALPHA = 0.75;
    int d, root = -1, active = 0;
    vector<int> ids, lc, rc, sub, live;
    vector<int16_t> coord, mn, mx;
    vector<unsigned char> alive, dim;
    unordered_map<int, int> idx;

    explicit KDTree(int dd, int cap) : d(dd) {
        ids.reserve(cap);
        lc.reserve(cap);
        rc.reserve(cap);
        sub.reserve(cap);
        live.reserve(cap);
        alive.reserve(cap);
        dim.reserve(cap);
        coord.reserve((size_t)cap * d);
        mn.reserve((size_t)cap * d);
        mx.reserve((size_t)cap * d);
        idx.reserve((size_t)cap * 2);
        idx.max_load_factor(0.7f);
    }

    void clear_nodes() {
        root = -1;
        active = 0;
        ids.clear();
        lc.clear();
        rc.clear();
        sub.clear();
        live.clear();
        coord.clear();
        mn.clear();
        mx.clear();
        alive.clear();
        dim.clear();
        idx.clear();
    }

    void build_from_flat(const FlatVDB& flat) {
        clear_nodes();
        active = flat.n;
        vector<int> nodes;
        nodes.reserve(flat.n);
        for (int p = 0; p < flat.n; ++p) {
            ids.push_back(flat.id[p]);
            lc.push_back(-1);
            rc.push_back(-1);
            sub.push_back(1);
            live.push_back(1);
            alive.push_back(1);
            dim.push_back(0);
            const int16_t* src = flat.vec + (i64)p * d;
            for (int i = 0; i < d; ++i) {
                coord.push_back(src[i]);
                mn.push_back(src[i]);
                mx.push_back(src[i]);
            }
            idx[flat.id[p]] = p;
            nodes.push_back(p);
        }
        if (!nodes.empty()) root = build(nodes, 0, (int)nodes.size());
    }

    int get(int p, int j) const { return coord[(size_t)p * d + j]; }

    bool less_point(int a, int b, int cd) const {
        int x = get(a, cd), y = get(b, cd);
        return x != y ? x < y : ids[a] < ids[b];
    }

    void add(int uid, const int* v) {
        int p = (int)ids.size();
        ids.push_back(uid);
        lc.push_back(-1);
        rc.push_back(-1);
        sub.push_back(1);
        live.push_back(1);
        alive.push_back(1);
        dim.push_back(0);
        for (int i = 0; i < d; ++i) {
            int16_t x = (int16_t)v[i];
            coord.push_back(x);
            mn.push_back(x);
            mx.push_back(x);
        }
        idx[uid] = p;
        ++active;
        root = insert(root, p);
    }

    void remove(int uid) {
        auto it = idx.find(uid);
        if (it == idx.end()) return;
        int p = it->second;
        if (!alive[p]) return;
        bool ok = false;
        root = erase(root, p, ok);
        --active;
    }

    void pull(int p) {
        sub[p] = 1;
        live[p] = alive[p] ? 1 : 0;
        size_t base = (size_t)p * d;
        for (int i = 0; i < d; ++i) mn[base + i] = mx[base + i] = coord[base + i];
        int ch[2] = {lc[p], rc[p]};
        for (int c : ch) {
            if (c < 0) continue;
            sub[p] += sub[c];
            live[p] += live[c];
            size_t cb = (size_t)c * d;
            for (int i = 0; i < d; ++i) {
                mn[base + i] = std::min(mn[base + i], mn[cb + i]);
                mx[base + i] = std::max(mx[base + i], mx[cb + i]);
            }
        }
    }

    void collect(int p, vector<int>& a) {
        if (p < 0) return;
        collect(lc[p], a);
        if (alive[p]) a.push_back(p);
        collect(rc[p], a);
    }

    int choose_dim(const vector<int>& a, int l, int r) const {
        int bd = 0, bs = -1;
        for (int j = 0; j < d; ++j) {
            int lo = get(a[l], j), hi = lo;
            for (int i = l + 1; i < r; ++i) {
                int x = get(a[i], j);
                if (x < lo) lo = x;
                if (x > hi) hi = x;
            }
            if (hi - lo > bs) {
                bs = hi - lo;
                bd = j;
            }
        }
        return bd;
    }

    int build(vector<int>& a, int l, int r) {
        if (l >= r) return -1;
        int cd = choose_dim(a, l, r);
        int m = (l + r) >> 1;
        nth_element(a.begin() + l, a.begin() + m, a.begin() + r,
                    [&](int x, int y) { return less_point(x, y, cd); });
        int p = a[m];
        dim[p] = (unsigned char)cd;
        lc[p] = build(a, l, m);
        rc[p] = build(a, m + 1, r);
        pull(p);
        return p;
    }

    int rebuild(int p) {
        vector<int> a;
        a.reserve(live[p]);
        collect(p, a);
        if (a.empty()) return -1;
        return build(a, 0, (int)a.size());
    }

    bool bad(int p) const {
        int lsz = lc[p] < 0 ? 0 : sub[lc[p]];
        int rsz = rc[p] < 0 ? 0 : sub[rc[p]];
        return max(lsz, rsz) > (int)(ALPHA * sub[p]) || live[p] * 3 < sub[p] * 2;
    }

    int insert(int p, int x) {
        if (p < 0) return x;
        int cd = dim[p];
        if (less_point(x, p, cd)) lc[p] = insert(lc[p], x);
        else rc[p] = insert(rc[p], x);
        pull(p);
        if (bad(p)) return rebuild(p);
        return p;
    }

    int erase(int p, int x, bool& ok) {
        if (p < 0) return -1;
        if (p == x) {
            alive[p] = 0;
            ok = true;
        } else {
            int cd = dim[p];
            if (less_point(x, p, cd)) {
                lc[p] = erase(lc[p], x, ok);
                if (!ok) rc[p] = erase(rc[p], x, ok);
            } else {
                rc[p] = erase(rc[p], x, ok);
                if (!ok) lc[p] = erase(lc[p], x, ok);
            }
        }
        pull(p);
        if (ok && live[p] == 0) return -1;
        if (ok && bad(p)) return rebuild(p);
        return p;
    }

    i64 l2_bound(int p, const int* q) const {
        i64 s = 0;
        size_t base = (size_t)p * d;
        for (int i = 0; i < d; ++i) {
            if (q[i] < mn[base + i]) {
                i64 z = (i64)mn[base + i] - q[i];
                s += z * z;
            } else if (q[i] > mx[base + i]) {
                i64 z = (i64)q[i] - mx[base + i];
                s += z * z;
            }
        }
        return s;
    }

    i64 ip_bound(int p, const int* q) const {
        i64 s = 0;
        size_t base = (size_t)p * d;
        for (int i = 0; i < d; ++i) s += (i64)q[i] * (q[i] >= 0 ? mx[base + i] : mn[base + i]);
        return s;
    }

    i64 exact_key(int p, int type, const int* q) const {
        size_t base = (size_t)p * d;
        i64 s = 0;
        if (type == 0) {
            for (int i = 0; i < d; ++i) {
                i64 z = (i64)q[i] - coord[base + i];
                s += z * z;
            }
            return s;
        }
        for (int i = 0; i < d; ++i) s += (i64)q[i] * coord[base + i];
        return -s;
    }

    struct SearchCtx {
        int type, k, limit, visited, hs;
        const int* q;
        i64* hk;
        int* hi;
        bool abort;
    };

    void push_ctx(SearchCtx& ctx, i64 key, int uid) const {
        if (ctx.hs < ctx.k) {
            ctx.hk[ctx.hs] = key;
            ctx.hi[ctx.hs] = uid;
            if (++ctx.hs == ctx.k) heap_build(ctx.hk, ctx.hi, ctx.k);
        } else if (key < ctx.hk[0] || (key == ctx.hk[0] && uid < ctx.hi[0])) {
            heap_replace(ctx.hk, ctx.hi, ctx.k, key, uid);
        }
    }

    void dfs_query(int p, SearchCtx& ctx) const {
        if (p < 0 || ctx.abort || live[p] == 0) return;
        if (++ctx.visited > ctx.limit) {
            ctx.abort = true;
            return;
        }
        if (ctx.hs == ctx.k) {
            if (ctx.type == 0) {
                if (l2_bound(p, ctx.q) > ctx.hk[0]) return;
            } else {
                if (-ip_bound(p, ctx.q) > ctx.hk[0]) return;
            }
        }
        if (alive[p]) push_ctx(ctx, exact_key(p, ctx.type, ctx.q), ids[p]);
        int l = lc[p], r = rc[p];
        if (l < 0) {
            dfs_query(r, ctx);
            return;
        }
        if (r < 0) {
            dfs_query(l, ctx);
            return;
        }
        i64 bl = (ctx.type == 0) ? l2_bound(l, ctx.q) : -ip_bound(l, ctx.q);
        i64 br = (ctx.type == 0) ? l2_bound(r, ctx.q) : -ip_bound(r, ctx.q);
        if (bl < br) {
            dfs_query(l, ctx);
            dfs_query(r, ctx);
        } else {
            dfs_query(r, ctx);
            dfs_query(l, ctx);
        }
    }

    bool query(int type, int K, const int* q, vector<int>& out, int visit_limit, int* visited_out = nullptr) const {
        out.clear();
        if (active == 0) return true;
        int k = min(K, active);
        i64 hk[100];
        int hi[100];
        SearchCtx ctx{type, k, visit_limit, 0, 0, q, hk, hi, false};

        dfs_query(root, ctx);
        if (visited_out) *visited_out = ctx.visited;
        if (ctx.abort) return false;
        for (int i = 0; i < ctx.hs; ++i) {
            int best = i;
            for (int j = i + 1; j < ctx.hs; ++j)
                if (hk[j] < hk[best] || (hk[j] == hk[best] && hi[j] < hi[best])) best = j;
            swap(hk[i], hk[best]);
            swap(hi[i], hi[best]);
        }
        out.reserve(ctx.hs);
        for (int i = 0; i < ctx.hs; ++i) out.push_back(hi[i]);
        return true;
    }
};

static inline void print_answer(const vector<int>& ans) {
    if (ans.empty()) {
        IO::ws("EMPTY\n");
        return;
    }
    for (int i = 0; i < (int)ans.size(); ++i) {
        if (i) IO::wc(' ');
        IO::wi(ans[i]);
    }
    IO::wc('\n');
}

struct StoredOp {
    unsigned char op;
    unsigned char qtype;
    int id;
    int k;
};

int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in> <out>\n", argv[0]);
        return 1;
    }
    freopen(argv[1], "r", stdin);
    freopen(argv[2], "w", stdout);
    auto _start_time = std::chrono::high_resolution_clock::now();
    int d = IO::ri();
    int q = IO::ri();

    vector<StoredOp> ops(q);
    vector<int16_t> vals((size_t)q * d);
    char tok[8];

    int query_cnt = 0, l2_cnt = 0, ip_cnt = 0, max_qblock = 0, cur_qblock = 0;
    int add_cnt = 0, del_cnt = 0;

    for (int step = 0; step < q; ++step) {
        IO::rt(tok);
        StoredOp o{};
        if (tok[0] == 'A') {
            o.op = 'A';
            o.id = IO::ri();
            for (int i = 0; i < d; ++i) vals[(size_t)step * d + i] = (int16_t)IO::ri();
            ++add_cnt;
            cur_qblock = 0;
        } else if (tok[0] == 'D') {
            o.op = 'D';
            o.id = IO::ri();
            ++del_cnt;
            cur_qblock = 0;
        } else {
            o.op = 'Q';
            o.qtype = (unsigned char)IO::ri();
            o.k = IO::ri();
            for (int i = 0; i < d; ++i) vals[(size_t)step * d + i] = (int16_t)IO::ri();
            ++query_cnt;
            if (o.qtype == 0) ++l2_cnt;
            else ++ip_cnt;
            ++cur_qblock;
            if (cur_qblock > max_qblock) max_qblock = cur_qblock;
        }
        ops[step] = o;
    }

    bool use_flat = false;
    if (d >= 24 && max_qblock >= 8) use_flat = true;
    if (ip_cnt > l2_cnt * 2 && d >= 16) use_flat = true;
    if (d <= 12) use_flat = false;

    int buf[128];
    vector<int> ans;

    if (use_flat) {
        FlatVDB db(d, q);
        static const int BMAX = 64;
        int bt[BMAX], bk[BMAX], bq[BMAX * 128];

        for (int step = 0; step < q; ++step) {
            const StoredOp& o = ops[step];
            const int16_t* src = vals.data() + (size_t)step * d;
            if (o.op == 'A') {
                for (int i = 0; i < d; ++i) buf[i] = src[i];
                db.add(o.id, buf);
            } else if (o.op == 'D') {
                db.remove(o.id);
            } else {
                int B = 0;
                while (step < q && B < BMAX && ops[step].op == 'Q') {
                    bt[B] = ops[step].qtype;
                    bk[B] = ops[step].k;
                    const int16_t* qsrc = vals.data() + (size_t)step * d;
                    for (int i = 0; i < d; ++i) bq[B * d + i] = qsrc[i];
                    ++B;
                    ++step;
                }
                --step;

                if (B > 1) db.query_batch_output(B, bt, bk, bq);
                else db.query_output(bt[0], bk[0], bq);
            }
        }
    } else {
        KDTree db(d, q);
        for (int step = 0; step < q; ++step) {
            const StoredOp& o = ops[step];
            const int16_t* src = vals.data() + (size_t)step * d;
            if (o.op == 'A') {
                for (int i = 0; i < d; ++i) buf[i] = src[i];
                db.add(o.id, buf);
            } else if (o.op == 'D') {
                db.remove(o.id);
            } else {
                for (int i = 0; i < d; ++i) buf[i] = src[i];
                db.query(o.qtype, o.k, buf, ans, INT_MAX / 4);
                print_answer(ans);
            }
        }
    }

    auto _end_time = std::chrono::high_resolution_clock::now();
    auto _duration = std::chrono::duration_cast<std::chrono::milliseconds>(_end_time - _start_time).count();
    {
        std::string _tf = std::string(argv[2]) + ".time";
        FILE* _f = fopen(_tf.c_str(), "w");
        if (_f) {
            fprintf(_f, "%lld\n", (long long)_duration);
            fclose(_f);
        }
    }
    IO::fl();
    return 0;
}
