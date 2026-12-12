/* qdirect.inc - runtime for plans without a core (qcomp v0.3): every outer instance of the generated walk determines
 * all registers; each instance goes through (3) all equations from the spec code, (4) the forward run of the block
 * recovered from the round-1 windows against the target, (5) the unique-block set, JSONL "hit" line. A failure of (3)
 * or (4) is a "bug" line (every step of a core-free plan is an explicit pivot), never skipped silently.
 * Exit codes: 0 done, 2 arguments, 3 target precondition, 5 bug lines. */

static double T0 = 0, CPU0 = 0, DEADLINE = 0, LAST_PROG = 0;
static int PROGRESS = 1, FIRST = 0, STOP_REASON = 0;
static const char *STOP_TXT[] = {"none", "deadline", "first", "max_hits", "phase_done", "exhausted", "precondition",
                                 "max_inst"};
static uint64_t MAX_HITS = 0, PRINT_HITS = 20, MAX_INST = 0;
static uint64_t INST = 0, C_SOL = 0, C_FWD = 0, HITS = 0, UNIQ_OVERFLOW = 0, BUGS = 0;
static double FIRST_HIT_T = -1, FIRST_HIT_CPU = -1;
static char TARGET_HEX[33];
static qrt_set UNIQUE;

static void print_progress(double now) {
    printf("{\"type\":\"progress\",\"t\":%.3f,\"cpu\":%.3f,\"ctr0\":%llu,\"inst\":%llu,\"cond_try\":%llu,"
           "\"cond_hit\":%llu,\"sols\":%llu,\"fwd\":%llu,\"hits\":%llu,\"bugs\":%llu}\n",
           now - T0, qrt_cpu() - CPU0, (unsigned long long)WALK_CTR0, (unsigned long long)INST,
           (unsigned long long)COND_TRY, (unsigned long long)COND_HIT, (unsigned long long)C_SOL,
           (unsigned long long)C_FWD, (unsigned long long)HITS, (unsigned long long)BUGS);
    fflush(stdout);
}

static int tick_stop(void) {
    double now = qrt_now();
    if (now >= DEADLINE) { STOP = 1; if (!STOP_REASON) STOP_REASON = 1; }
    if (PROGRESS && now - LAST_PROG >= 1.0) { LAST_PROG = now; print_progress(now); }
    return STOP;
}

static void report_bug(const char *where) {
    BUGS++;
    if (BUGS <= 20) {
        printf("{\"type\":\"bug\",\"where\":\"%s\",\"inst\":%llu}\n", where, (unsigned long long)INST);
        fflush(stdout);
    }
}

static void on_instance(void) {
    if (MAX_INST && INST >= MAX_INST) { STOP = 1; STOP_REASON = 7; return; }
    INST++;
    fill_bound();
    if (!check_all()) { report_bug("check_all"); return; }            /* (3) all equations, spec code */
    C_SOL++;
    uint32_t M[16] = {0};
    for (int step = 0; step < NSTEPS && step < 16; step++) M[SPEC_G[step]] = window(step);
    if (!forward_ok(M)) { report_bug("forward"); return; }             /* (4) forward run against the target */
    C_FWD++;
    int u = qrt_set_add(&UNIQUE, M);                                   /* (5) unique blocks */
    if (u == 0) return;
    if (u < 0) { UNIQ_OVERFLOW++; return; }
    HITS++;
    double t = qrt_now() - T0, cpu = qrt_cpu() - CPU0;
    if (HITS == 1) { FIRST_HIT_T = t; FIRST_HIT_CPU = cpu; }
    if (HITS <= PRINT_HITS) {
        char hex[129];
        qrt_hex_block(M, hex);
        printf("{\"type\":\"hit\",\"n\":%llu,\"t\":%.6f,\"cpu\":%.6f,\"inst\":%llu,\"ctr0\":%llu,\"block\":\"%s\"}\n",
               (unsigned long long)HITS, t, cpu, (unsigned long long)INST, (unsigned long long)WALK_CTR0, hex);
        fflush(stdout);
    }
    if (FIRST) { STOP = 1; STOP_REASON = 2; }
    if (MAX_HITS && HITS >= MAX_HITS) { STOP = 1; STOP_REASON = 3; }
}

static uint64_t derive(uint64_t seed, uint64_t tag) {
    uint64_t s = seed ^ (tag * 0xA0761D6478BD642Full);
    return qrt_sm(&s);
}

static void need(int ok, const char *key) {
    if (!ok) { fprintf(stderr, "bad value for '%s'\n", key); exit(2); }
}

int main(int argc, char **argv) {
    /* same argument names as the core runtime; table/model arguments are accepted and ignored (no core) */
    static const char *const known[] = {"target", "seed", "seconds", "ts", "samples", "sfam", "relax", "holdout",
                                        "hfam", "planted", "kmax", "neutral_cap", "inner_cap", "first", "max_hits",
                                        "print_hits", "start", "progress", "max_inst", "enum", "prefilter",
                                        "filter_path", NULL};
    qrt_kv kv[32];
    int nkv = qrt_parse_args(argc, argv, known, kv, 32);
    const char *tg = qrt_get(kv, nkv, "target", NULL);
    if (!tg || strlen(tg) != 32 || strspn(tg, "0123456789abcdef") != 32) {
        fprintf(stderr, "target=<32 lowercase hex digits: state before feed-forward, little-endian A,B,C,D>\n");
        return 2;
    }
    memcpy(TARGET_HEX, tg, 33);
    for (int i = 0; i < 4; i++) {
        uint32_t w = 0;
        for (int b = 0; b < 4; b++) {
            unsigned x;
            sscanf(tg + 8 * i + 2 * b, "%2x", &x);
            w |= (uint32_t)x << (8 * b);
        }
        TGT[i] = w;
    }
    uint64_t seed = 1, neutral_cap = 65536, inner_cap = 0, first = 0, start = 0, progress = 1, ignored = 0;
    uint64_t prefilter = 1, filter_path = 1;
    double seconds = 10;
    need(qrt_u64(qrt_get(kv, nkv, "seed", "1"), &seed), "seed");
    need(qrt_f64(qrt_get(kv, nkv, "seconds", "10"), &seconds) && seconds > 0, "seconds");
    need(qrt_u64(qrt_get(kv, nkv, "neutral_cap", "65536"), &neutral_cap), "neutral_cap");
    need(qrt_u64(qrt_get(kv, nkv, "inner_cap", "0"), &inner_cap), "inner_cap");
    need(qrt_u64(qrt_get(kv, nkv, "first", "0"), &first) && first <= 1, "first");
    need(qrt_u64(qrt_get(kv, nkv, "max_hits", "0"), &MAX_HITS), "max_hits");
    need(qrt_u64(qrt_get(kv, nkv, "print_hits", "20"), &PRINT_HITS), "print_hits");
    need(qrt_u64(qrt_get(kv, nkv, "start", "0"), &start) && start < 0x100000000ull, "start");
    need(qrt_u64(qrt_get(kv, nkv, "progress", "1"), &progress) && progress <= 1, "progress");
    need(qrt_u64(qrt_get(kv, nkv, "max_inst", "0"), &MAX_INST), "max_inst");
    need(qrt_u64(qrt_get(kv, nkv, "prefilter", "1"), &prefilter) && prefilter <= 1, "prefilter");
    need(qrt_u64(qrt_get(kv, nkv, "filter_path", "1"), &filter_path) && filter_path <= 1, "filter_path");
    PREFILTER = (int)prefilter;
    FILTER_PATH = (int)filter_path;
    need(qrt_u64(qrt_get(kv, nkv, "ts", "1"), &ignored), "ts");
    need(qrt_u64(qrt_get(kv, nkv, "kmax", "5"), &KMAX) && KMAX <= 32, "kmax");
    FIRST = (int)first;
    PROGRESS = (int)progress;
    T0 = qrt_now(); CPU0 = qrt_cpu(); DEADLINE = T0 + seconds; LAST_PROG = T0;
    char utc[32];
    qrt_utc(utc, sizeof utc);
    R(-4) = IV_Q[0]; R(-3) = IV_Q[1]; R(-2) = IV_Q[2]; R(-1) = IV_Q[3];
    for (int i = 0; i < 4; i++) R(TGT_REGS[i]) = TGT[i];
    printf("{\"type\":\"header\",\"codegen\":\"%s\",\"design\":\"%s\",\"design_sha256\":\"%s\",\"plan_sha256\":\"%s\","
           "\"spec\":\"%s\",\"steps\":%d,\"block\":\"raw\",\"iv\":\"standard\",\"state\":\"before feed-forward\","
           "\"dcore\":0,\"nvar\":0,\"nguess\":0,\"levels\":\"%s\",\"target\":\"%s\",\"seed\":%llu,\"seconds\":%.3f,"
           "\"neutral_cap\":%llu,\"inner_cap\":%llu,\"first\":%llu,\"max_hits\":%llu,\"start\":%llu,\"max_inst\":%llu,"
           "\"prefilter\":%d,\"filter_path\":%d,"
           "\"utc\":\"%s\"}\n",
           CODEGEN, DESIGN_NAME, DESIGN_SHA, PLAN_SHA, SPEC_NAME, NSTEPS, LEVELS_TXT, TARGET_HEX,
           (unsigned long long)seed, seconds, (unsigned long long)neutral_cap, (unsigned long long)inner_cap,
           (unsigned long long)first, (unsigned long long)MAX_HITS, (unsigned long long)start,
           (unsigned long long)MAX_INST, PREFILTER, FILTER_PATH, utc);
    fflush(stdout);
    if (!qrt_set_init(&UNIQUE, 1u << 18)) { fprintf(stderr, "out of memory\n"); return 6; }
    NEUTRAL_CAP = neutral_cap;
    INNER_LIMIT = inner_cap ? inner_cap : 0x100000000ull;
    WALK_START = start;
    GUESS_FILTER = 0;
    uint64_t key = derive(seed, 4);
    WALK_RNG = derive(key, 99);
    double t_s0 = qrt_now();
    double cpu_s0 = qrt_cpu();
    outer_walk(key);
    if (!STOP_REASON) STOP_REASON = PRECOND_FAIL ? 6 : 5;
    double t = qrt_now() - T0, cpu_stop = qrt_cpu(), cpu = cpu_stop - CPU0;
    int code = BUGS ? 5 : (PRECOND_FAIL ? 3 : 0);
    printf("{\"type\":\"summary\",\"stop\":\"%s\",\"t\":%.6f,\"cpu\":%.6f,\"t_search\":%.6f,"
           "\"cpu_startup\":%.6f,\"cpu_search\":%.6f,\"ctr0_start\":%llu,"
           "\"ctr0_last\":%llu,\"inst\":%llu,\"skip_kmax\":0,\"cond_try\":%llu,\"cond_hit\":%llu,\"abs\":%llu,"
           "\"fatal\":%llu,\"sols\":%llu,\"fwd\":%llu,\"hits\":%llu,\"unique_overflow\":%llu,\"bugs\":%llu,"
           "\"first_hit_t\":%.6f,\"first_hit_cpu\":%.6f,\"exit\":%d}\n",
           STOP_TXT[STOP_REASON], t, cpu, qrt_now() - t_s0,
           cpu_s0 - CPU0, cpu_stop - cpu_s0, (unsigned long long)start,
           (unsigned long long)WALK_CTR0, (unsigned long long)INST, (unsigned long long)COND_TRY,
           (unsigned long long)COND_HIT, (unsigned long long)C_FWD, (unsigned long long)C_FWD,
           (unsigned long long)C_SOL, (unsigned long long)C_FWD, (unsigned long long)HITS,
           (unsigned long long)UNIQ_OVERFLOW, (unsigned long long)BUGS, FIRST_HIT_T, FIRST_HIT_CPU, code);
    fflush(stdout);
    return code;
}
