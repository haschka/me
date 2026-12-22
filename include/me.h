/* qe - qwen4exp inference engine
 *
 * CPU-only, bandwidth-first design. See docs/DESIGN.md for the measured
 * budget this code is tuned against.
 */
#ifndef ME_H
#define ME_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ types */

/* ggml type ids. Values are fixed by the GGUF on-disk format. The
 * (block_ne, bytes_per_block) table was recovered from the shard offsets of
 * the checkpoint itself (0 chain errors against file size) rather than
 * assumed, because a wrong entry silently misreads every tensor. */
typedef enum {
    ME_F32 = 0,
    ME_F16 = 1,
    ME_Q4_0 = 2,
    ME_Q4_1 = 3,
    ME_Q5_0 = 6,
    ME_Q5_1 = 7,
    ME_Q8_0 = 8,
    ME_Q2_K = 10,
    ME_Q3_K = 11,
    ME_Q4_K = 12,
    ME_Q5_K = 13,
    ME_Q6_K = 14,
    ME_IQ2_XXS = 16,
    ME_IQ2_XS = 17,
    ME_IQ3_XXS = 18,
    ME_IQ1_S = 19,
    ME_IQ4_NL = 20,
    ME_IQ3_S = 21,
    ME_IQ2_S = 22,
    ME_IQ4_XS = 23,
    ME_IQ1_M = 29,
    ME_BF16 = 30,
    ME_MXFP4 = 39, /* 32 weights: one E8M0 exponent byte, sixteen bytes of e2m1 nibbles */
    ME_TYPE_COUNT = 40
} me_type;

typedef struct {
    uint32_t block_ne; /* elements per block */
    uint32_t block_sz; /* bytes per block */
    const char *name;
} me_type_info;

const me_type_info *me_type_info_of(me_type t);
long me_type_bpw_x1000(me_type t); /* bits per weight * 1000 */

/* On-disk block layouts (little endian, packed). */
typedef struct {
    uint16_t d;
} me_half;

typedef struct {
    me_half d;
    int8_t qs[32];
} me_block_q8_0; /* 34 bytes / 32 weights, 8.5 bpw */

typedef struct {
    uint8_t ql[128]; /* low 4 bits */
    uint8_t qh[64];  /* high 2 bits, four weights per byte */
    int8_t scales[16];
    me_half d;
} me_block_q6_k; /* 210 bytes / 256 weights, 6.5625 bpw */

typedef struct {
    me_half d;
    uint8_t qh[4]; /* the fifth bit of each quant: bit j feeds weight j, bit j+12 weight j+16 */
    uint8_t qs[16]; /* low nibbles are weights 0..15, high nibbles weights 16..31 */
} me_block_q5_0; /* 22 bytes / 32 weights, 5.5 bpw */

typedef struct {
    me_half d;        /* super-block scale for the eight sub-block scales */
    me_half dmin;     /* ... and for the eight sub-block minima */
    uint8_t scales[12]; /* eight 6-bit scales and eight 6-bit minima, packed */
    uint8_t qs[128]; /* one byte feeds two weights 32 apart: low nibble first, high second */
} me_block_q4_k; /* 144 bytes / 256 weights, 4.5 bpw */

typedef struct {
    me_half d;
    uint8_t qs[16]; /* two 4-bit codebook indices per byte */
} me_block_iq4_nl; /* 18 bytes / 32 weights, 4.5 bpw */

typedef struct {
    me_half d;
    uint8_t qs[64];    /* codebook index, low 8 bits */
    uint8_t qh[8];     /* codebook index, 9th bit, one per pair of qs bytes */
    uint8_t signs[32]; /* one sign per weight */
    uint8_t scales[4]; /* two 4-bit scales per byte */
} me_block_iq3_s; /* 110 bytes / 256 weights, 3.4375 bpw */

typedef struct {
    me_half d;
    uint16_t scales_h; /* high 2 bits of the six-bit sub-block scales */
    uint8_t scales_l[4];
    uint8_t qs[128];
} me_block_iq4_xs; /* 136 bytes / 256 weights, 4.25 bpw */

typedef struct {
    uint8_t e;      /* E8M0 shared exponent: the block's scale is 2^(e-128) against the doubled table */
    uint8_t qs[16]; /* low nibbles are weights 0..15, high nibbles weights 16..31 */
} me_block_mxfp4; /* 17 bytes / 32 weights, 4.25 bpw */

_Static_assert(sizeof(me_block_mxfp4) == 17, "mxfp4 block must be 17 bytes");
_Static_assert(sizeof(me_block_q8_0) == 34, "q8_0 block must be 34 bytes");
_Static_assert(sizeof(me_block_q6_k) == 210, "q6_K block must be 210 bytes");
_Static_assert(sizeof(me_block_q5_0) == 22, "q5_0 block must be 22 bytes");
_Static_assert(sizeof(me_block_q4_k) == 144, "q4_K block must be 144 bytes");
_Static_assert(sizeof(me_block_iq4_nl) == 18, "iq4_nl block must be 18 bytes");
_Static_assert(sizeof(me_block_iq3_s) == 110, "iq3_s block must be 110 bytes");
_Static_assert(sizeof(me_block_iq4_xs) == 136, "iq4_xs block must be 136 bytes");

/* One unit of pool work: `nthreads` slices of a task, each run as
 * fn(arg, slot, nthreads). See me_pool_run for the contract and
 * me_pool_run_items for running several of them in one dispatch. */
typedef void (*me_task_fn)(void *arg, int tid, int nthreads);

#define ME_POOL_MAX_ITEMS 32

typedef struct {
    me_task_fn fn;
    void      *arg;
    int        nthreads;
    uint32_t   deps; /* bit i set => item i's every slot runs before this one's first */
} me_pool_item;

/* --------------------------------------------------------------- gguf file */

#define ME_MAX_SHARDS 8
#define ME_MAX_NAME 128

typedef struct me_model me_model;

typedef struct {
    char name[ME_MAX_NAME];
    uint64_t ne[4];
    int ndim;
    me_type type;
    int shard;   /* index into the owner's shards[] */
    uint64_t off; /* byte offset within that shard */
    uint64_t bytes;
    /* Flat per-expert view (MoE only): expert i starts at i*expert_stride. */
    uint32_t n_experts;
    uint64_t expert_stride;
    int is_replicated;
    /* 0: a tensor of the file. 1: a row range of another tensor, named the way a
     * checkpoint that ships the two halves separately names them (src/gguf.c,
     * split_views) - the same bytes, so anything that totals the file skips it.
     * 2: a tensor whose every row is covered by such views, which nothing walks
     * under its own name, so anything that stages a copy per matrix skips it. */
    int view;
    /* Which model this row was read out of. A forward pass holds one model and walks
     * a draft head's extra layer out of another (docs/DESIGN.md §4), and an offset is
     * nothing without the volume it indexes, so a row carries its own home and
     * `me_tensor_data` answers from that rather than from the handle it was handed. */
    me_model *owner;
} me_tensor;

typedef struct {
    const char *path;
    int fd;
    void *map;
    size_t map_len;   /* length of the mapping */
    size_t file_len;  /* st_size */
    size_t alignment; /* general.alignment for this volume */
    size_t data_off;  /* start of the tensor data section */
    uint64_t off_base;/* the smallest tensor offset in this volume */
    uint64_t n_tensors;
    int first;        /* volume 0, holds the authoritative metadata */
    int staged;       /* map is a private RAM arena, not a file mapping */
} me_shard;

typedef struct me_model me_model;

me_model *me_open(const char *path, unsigned flags);
void me_close(me_model *m);

#define ME_M_NONE 0u /* no open flags: stage however me_open thinks best */

/* How me_open gets the volume bytes. The default matters more on this host than
 * any kernel flag here: the checkpoint lives on ZFS, and the pool's ARC is
 * capped at 1 GiB against an 87 GiB file, so a demand-paged MAP_SHARED mapping
 * is not a slow cache, it is no cache - every expert row read is a raidz2
 * stripe seek. Staging the volumes into RAM once, at open, is the only way the
 * routed pools can be read at memory speed at all.
 *
 * "No opinion" is therefore the zero value, so that a caller who passes nothing
 * interesting in cannot accidentally become a process that reads the model from
 * disk between tokens: 0 means ME_STAGE_AUTO, and demand-paged mapping has to be
 * asked for by name. */
#define ME_STAGE_AUTO 0u /* the best backing that keeps every byte resident */
#define ME_STAGE_RAM 1u  /* private anonymous arena, read in, then mlock()ed */
#define ME_STAGE_HUGE 2u /* as RAM but 2 MiB hugetlb pages (needs a pool) */
#define ME_STAGE_MMAP 4u /* demand-paged MAP_SHARED: fast open, disk per miss.
                          * Metadata-only use; never a good reading path. */
/* Ask for a stage mode me_open cannot honour: without STRICT it falls back down
 * the list (HUGE -> RAM) and me_model_stage_method() says which it got. With
 * STRICT there is no fallback to demand-paged mapping at all: a mode that cannot
 * be honoured is an error naming the two numbers that decided it, because a
 * process holding a checkpoint has to have the checkpoint in memory. AUTO with
 * STRICT - what an engine asks for - means hugetlbfs arena if a pool is big
 * enough, else private RAM if the checkpoint fits with room to spare, else no
 * engine. */
#define ME_STAGE_STRICT 8u
/* Ask for 2 MiB transparent huge pages inside whichever backing was chosen.
 * Deliberately orthogonal instead of a fourth mode: THP are opportunistic (a
 * pool reservation by root is not), and the point of the split is to be able to
 * measure whether 2 MiB pages are worth anything here at all. Set with
 * ME_THP=1. */
#define ME_STAGE_THP 16u
/* This open is for metadata and nothing else: headers, tensor table, tokenizer.
 * It is the one thing ME_STAGE_MMAP is good for: it answers "what is in this
 * file" without laying a hand on the weight bytes. Paired with MMAP it says "I
 * know these bytes are not resident, and I am not going to read them on behalf
 * of a token"; without it, an engine refuses to open a checkpoint that is not in
 * memory. */
#define ME_STAGE_DESCRIBE 32u
/* Which mode bits are set (0 = ME_STAGE_AUTO, no opinion). */
#define ME_STAGE_MODE(f) ((f) & (ME_STAGE_RAM | ME_STAGE_HUGE | ME_STAGE_MMAP))

const char *me_strerror(void);

size_t me_tensor_count(me_model *m);
int me_model_volumes(me_model *m); /* resolved shard volumes (1 for a single file) */
const me_tensor *me_tensor_by_index(me_model *m, size_t i);
const me_tensor *me_tensor_by_name(me_model *m, const char *name);
/* Metadata lookups. Returns 0 and writes *out on success, -1 when the key is
 * absent or holds another type - so test `== 0`, not truthiness. */
int me_model_get_int(me_model *m, const char *key, long long *out);
int me_model_get_float(me_model *m, const char *key, double *out);
int me_model_get_str(me_model *m, const char *key, const char **out);
int me_model_get_arr_int(me_model *m, const char *key, const long long **out, size_t *n);
int me_model_get_arr_str(me_model *m, const char *key, const char *const **out, size_t *n);
/* f32 and f64 arrays alike, widened to double as the reader stores them. */
int me_model_get_arr_real(me_model *m, const char *key, const double **out, size_t *n);
int me_model_get_arr_len(me_model *m, const char *key, size_t *n);

/* Host pointer for a tensor's bytes, or NULL if not resident. */
/* Host pointer for a tensor's bytes, or NULL if not mapped. Tensor offsets in
 * the info table count from the start of that volume's data section, so this
 * is map + data_off + (off - off_base): dropping the header term displaces
 * every read by the size of the volume header, which is small enough to look
 * like plausible data and enough to misalign every quantization block. */
const void *me_tensor_data(me_model *m, const me_tensor *t);

/* Page-fault / TLB behaviour diagnostics for one tensor. */
void me_tensor_describe(me_model *m, const me_tensor *t, char *buf, size_t n);

/* Demand-page (and optionally mlock) a chosen set of tensors. Returns MiB
 * touched, or -1. Prefer this over warming whole volumes: the checkpoint is
 * 87 GiB on spinning disk. */
int me_model_warm(me_model *m, const char *const *names, int nnames, int mlock_it);

/* What me_open actually did with the volume bytes: "mmap", "ram" or "hugetlb",
 * which is the difference between reading an expert row in 12 us and in 4 ms on
 * this host. `cached` counts bytes that came back from a previous run's staging
 * arena instead of off disk. Nothing here times the load: where the bytes ended
 * up is the fact worth reporting, how long the device took is not a quantity
 * this engine measures or optimises. */
const char *me_model_stage_method(me_model *m);
size_t me_model_stage_bytes(me_model *m);
size_t me_model_stage_cached(me_model *m);
/* 0 = reclaimable, 1 = mlock()ed, 2 = hugetlb (never pageable in the first
 * place, so there was nothing to pin). */
int me_model_stage_pinned(me_model *m);

/* ----------------------------------------------------------------- kernels */

/* y[r] = dot(W row r, x). W rows are contiguous, K elements per row,
 * ldd expressed in blocks (elements for f32).
 *
 * The three buffers are marked restrict because no caller in the engine has
 * ever overlapped them: W is staged checkpoint bytes, x is an activation row,
 * y is a scratch row, and an alias between any two would change the product
 * rather than merely the speed. That is the audit this header is asserting, and
 * the same holds for the primitives below: only buffers a call site provably
 * keeps apart are marked, which is why the norm and activation pairs below are
 * not - in-place is a supported use of those (`me_silu(f->lo, f->lo, ...)`,
 * `me_rms_norm_grouped(iq, ..., iq, ...)`), `make fast` pins it, and marking
 * such a pair would be a bug wearing a hint.
 *
 * What the marking bought is counted, not hoped. The quantized and f32 kernels
 * come out of the compiler instruction for instruction the same either way -
 * they are hand-written intrinsics, so there was nothing left to ask - and four
 * of the elementwise primitives lose a duplicate version that only the alias
 * question was causing: me_axpy 199 instructions to 137,
 * me_stream_inject_add 293 to 210, me_rope_apply 414 to 400,
 * me_rms_norm_grouped 461 to 451. The read walk is where it was before,
 * 75-78 GB/s, which is the honest summary: this is the compiler stopping having
 * to ask, not the memory controller going faster. */
void me_gemv_q8_0(const void *restrict W, const float *restrict x, float *restrict y,
                  long n_rows, long K, long ldd_blocks);
void me_gemv_f32(const void *restrict W, const float *restrict x, float *restrict y,
                 long n_rows, long K, long ldd);
void me_gemv_q6_k(const void *restrict W, const float *restrict x, float *restrict y,
                  long n_rows, long K, long ldd_blocks);
void me_gemv_q4_k(const void *restrict W, const float *restrict x, float *restrict y,
                  long n_rows, long K, long ldd_blocks);
void me_gemv_q5_0(const void *restrict W, const float *restrict x, float *restrict y,
                  long n_rows, long K, long ldd_blocks);
void me_gemv_iq4_nl(const void *restrict W, const float *restrict x, float *restrict y,
                    long n_rows, long K, long ldd_blocks);
void me_gemv_iq3_s(const void *restrict W, const float *restrict x, float *restrict y,
                   long n_rows, long K, long ldd_blocks);
void me_gemv_iq4_xs(const void *restrict W, const float *restrict x, float *restrict y,
                    long n_rows, long K, long ldd_blocks);
void me_gemv_bf16(const void *restrict W, const float *restrict x, float *restrict y,
                  long n_rows, long K, long ldd);

/* Q8_0 with T activations through one dequantised weight row: the block is
 * widened, converted and scaled once and then multiplied against all T rows, so
 * the arithmetic a chunk pays per token stops growing with T. Chunking the walk
 * already shares the weight bytes; this shares the work done on them, which is
 * what the ALU-bound part of ingestion is made of.
 *
 * The x/y layout is me_gemv_multi_t's: consecutive tokens x_stride and y_stride
 * apart, every y[t][r] written exactly once. T must be at least 2 to be worth it;
 * T of 1 falls through to the single-row kernel.
 *
 * Not bit-identical to T calls of me_gemv_q8_0. Two accumulator chains per token
 * is the most that fits in sixteen ymm registers alongside a dequantised block
 * (the single-row kernel's four would need 4T+1), and a different number of chains
 * is a different order of summation. Measured against a double reference: 2.3e-5
 * worst relative over the shapes bench_kern walks, 9e-5 across the 512 MiB span
 * bench_alu times. */
void me_gemv_q8_0_multi(const void *restrict W, const float *restrict x, float *restrict y,
                        long n_rows, long K, long ldd_blocks, int T, long x_stride,
                        long y_stride);

/* IQ3_S and IQ4_NL with T activations through one dequantised weight row: the same
 * sharing as me_gemv_q8_0_multi, for the two formats the routed experts are stored
 * in and for a sharper reason. Those two are not bandwidth-bound: 60 and 44 GB/s
 * against the 76-79 GB/s ceiling this host reaches for a flat read (`make alu`),
 * because a block of iq3_s costs eight 256-entry grid lookups, a sign spread and a
 * compare per 32 weights. A chunk of T tokens multiplies the same bytes T times, so
 * that is T-1 copies of the most expensive arithmetic in the step.
 *
 * The rows arrive as pointers and not as a stride, which is the one difference from
 * the Q8_0 form and the reason it is a separate entry point: the T rows that chose
 * one expert are wherever the routing left them, and gathering them next to each
 * other costs a pass over T x K floats per call to save nothing.
 *
 * Not bit-identical to T single-row calls, for the same reason as the Q8_0 form: the
 * block scale moves onto the weight before the first multiply so one dequantised
 * block can serve all T rows, and there are two accumulator chains per token instead
 * of four. bench_kern holds it to 1e-3 relative against the double reference in
 * src/kern_iq.c, and `make moe` holds the pass that calls it to 1e-4 of the mean
 * magnitude of what it sums.
 *
 * T is the number of rows in xs/ys; every ys[t][r] is written exactly once. */
void me_gemv_iq4_nl_multi(const void *restrict W, const float *const *restrict xs,
                          float *const *restrict ys, long n_rows, long K, long ldd_blocks,
                          int T);
void me_gemv_iq3_s_multi(const void *restrict W, const float *const *restrict xs,
                         float *const *restrict ys, long n_rows, long K, long ldd_blocks,
                         int T);

/* The shared-dequant forms behind one dtype argument, for a caller that walks experts
 * and must not care which kernel it is calling: IQ4_NL and IQ3_S today, the two
 * formats this checkpoint reaches a projection with. `ldd` is in blocks. T < 2, a
 * type with no shared form, or an empty matrix returns -1 having written nothing, so
 * the caller can fall back to T single-row calls without a second type table. */
int me_gemv_multi_ptrs_t(me_type t, const void *restrict W, const float *const *xs,
                         float *const *ys, int T, long n_rows, long K, long ldd);
/* 1 when the dispatcher above has one, for a caller that has to know before it has
 * written anywhere. Same list, adjacent by construction. */
int me_gemv_multi_ptrs_has(me_type t);

/* Dtype-agnostic row of the above. The MoE needs it: gate/up are IQ3_S in
 * some layers and Q8_0 in others, and down is IQ4_NL or Q8_0, so the expert
 * loop must not care which kernel it is calling. `ldd` is in blocks for the
 * quantized types and in elements for f32/bf16. Returns 0, or -1 for a type
 * with no kernel (silently skipping would score the call as a zero logit). */
int me_gemv_t(me_type t, const void *restrict W, const float *restrict x, float *restrict y,
              long n_rows, long K, long ldd);

/* The same product for T activations against one weight matrix, with the weight
 * bytes read once for all T instead of T times.
 *
 * Prefill and a batched decode step have exactly this shape: every token needs
 * the whole matrix, and a weight byte can only be paid for once if all T uses
 * of it happen while it is still close. So the loop is blocked over weight rows:
 * take a block of rows that fits in the L2 of a core, run the ordinary
 * single-vector kernel over that block once per token, move on. For most types
 * nothing about the arithmetic changes - each y[t][r] is produced by the same
 * kernel call on the same inputs as a standalone me_gemv_t, so the results are
 * bit-identical to T separate calls, and the DRAM cost of the matrix becomes
 * row_bytes * n_rows / T per token.
 *
 * Q8_0 with T >= 2 is the exception and the reason the walk is not just a loop:
 * it goes through me_gemv_q8_0_multi, which shares one dequantised block between
 * the T tokens instead of converting it T times. That reassociates, so a chunked
 * Q8_0 product is not bit-identical to the T decode steps it replaces; bench_kern
 * holds it to 1e-3 relative against a double reference (2.3e-5 observed), and
 * `make prefix` is what checks the chunked trunk against the cold one.
 *
 * x holds T rows of K activations, consecutive tokens x_stride elements apart
 * (0 for K). y holds T rows, consecutive tokens y_stride apart (0 for n_rows);
 * every y[t][r] is written exactly once, so nothing needs pre-clearing.
 * row_bytes is the stride between weight rows in bytes, which is what a caller
 * with a me_tensor already has: `t->bytes / t->ne[1]`, the arithmetic
 * src/forward.c's tensor_row_bytes and src/moe.c's row_bytes_of do for their own
 * walks (neither is exported, so a new caller writes the division). block_bytes bounds a
 * row block; 0 takes a default of 1 MiB, half of a 2 MiB L2 so the block leaves
 * room for the T activation rows and their output. Returns 0, or -1 for a type
 * with no kernel, in which case nothing is written.
 */
int me_gemv_multi_t(me_type t, const void *restrict W, const float *restrict x,
                    float *restrict y, long n_rows, long K,
                    long ldd, int T, long x_stride, long y_stride, size_t row_bytes,
                    size_t block_bytes);
long me_type_block_ne(me_type t);

/* ------------------------------------------------ int8 panels and integer walks
 *
 * Every format this checkpoint stores weights in puts a scale in front of every 32
 * weights, and the shared-dequant walks above use that once per 32 weights to turn
 * the weight bytes back into floats: four converts, four multiplies, and then four
 * FMAs per token row against four loads of that token's activations. Recoding the
 * *activations* to int8 instead moves the float work off the token: a 32-weight
 * group against a 32-activation group is one vpdpbusd, whose result leaves i32 for
 * f32 once per 32 weights into a multiply by the two scales and an FMA. Five
 * vector ops per 32 weights per token where the walk above paid eight ops and eight
 * loads, and a token row of the panel is a quarter of the bytes, which at T=8
 * and K=2560 is the difference between a panel that rides in L1 and one that
 * displaces the weights it is multiplied against (ideas.md 7.10, where this was
 * measured one term at a time before it was written).
 *
 * vpdpbusd multiplies unsigned by signed, so one side carries a +128. It goes on the
 * weights (an exact xor of the sign bit) because the correction to the sum is then
 * 128 times the sum of the *activation* block, which every output row of the walk
 * shares and the quantiser computes once, instead of 128 times the sum of the
 * weights, which each output row pays for again.
 *
 * A panel row is therefore three things per 32 activations: the int8 values, their scale
 * `s`, and `p` = -16 times their sum *as an integer*: the 128-times-the-sum correction
 * owed back, in the form vpdpbusd's accumulator wants it - one eighth of it per lane,
 * because the eight lanes' horizontal sum adds the eight shares back into the one block
 * total, and negative because it is a subtraction the seed does for free rather than an
 * op the exit pays. Both arrays are one value per 32 activations. The recode is exact
 * where exactness is cheap: `p` is the sum of the values that were actually stored, and
 * 16 * sum of 32 values each under 128 is under 2^16, so the seed is an exact integer
 * against an exact integer rather than two large f32s that happen to be near each other.
 * A block whose widest value is zero, not a number, or infinite comes back as zeros with
 * a zero scale, which is what the f32 walks do with such a row. */
typedef struct {
    int8_t *x8;    /* token t's values at x8 + (size_t)t * stride8 */
    float *s;      /* token t's block scales at s + (size_t)t * nb */
    int32_t *p;    /* token t's bias seeds at p + (size_t)t * nb */
    long stride8;  /* bytes between token rows of x8, normally K */
    long nb;       /* 32-value blocks in a row, K / 32 */
} me_i8panel;

/* One row, and T rows `x_stride` apart, which is also how a caller gathers: the source
 * rows need not be the panel's order, only `x_stride` apart. `x8` needs K bytes, `s` and
 * `p` K/32 values each; K rounds down to whole 32-value blocks, as every tensor this is
 * used on does. */
void me_quant_q8_0_row(const float *restrict x, int8_t *restrict x8, float *restrict s,
                       int32_t *restrict p, long K);
void me_quant_q8_0_rows(const float *restrict x, long x_stride, int8_t *restrict x8,
                        float *restrict s, int32_t *restrict p, long T, long K);

/* One row again, with one scale for the whole row instead of one per 32 values: `s` is
 * still one float per 32 activations, every one of them equal, which is what makes the
 * panel this writes a valid panel for a walk that reads `s[b]`. What the equal scales buy
 * is that a walk can hoist the product of the two scales out of its token loop, and what
 * they cost is range - one outlier spends itself on the resolution of the row. Only the
 * signed codebook walks read such a panel differently (`me_i8_rowscale`); every other walk
 * takes it as the per-block panel it already knows how to read. */
void me_quant_q8_0_row_rs(const float *restrict x, int8_t *restrict x8, float *restrict s,
                          int32_t *restrict p, long K);

/* n_rows output rows of one weight matrix against T rows of a panel, with the panel
 * read once for the token group rather than once per output row and one f32 exit
 * serving every output row of the tile. ys[t] is the i-th token row's output vector, and
 * every ys[t][r] is written exactly once for r in [0, n_rows).
 *
 * The panel is read in its own order - token row t is panel row t - because the walk that
 * is worth having keeps three panel cursors per token row in registers, and indexing them
 * through a `rows` array is what put them on the stack and gave the whole win back. A
 * caller whose tokens are a *set* of rows rather than a run of them quantises them into
 * the panel in the order it wants, which is one pass over T x K floats it is doing
 * anyway, and gets a contiguous panel out of it.
 *
 * Not bit-identical to the walk it replaces, and not trying to be: the activations are
 * a different number, quantised to 7 bits and a scale per 32 values, which is the same
 * recode a Q8_0 key/value cache already makes of a vector this one multiplies exactly.
 * What it costs is measured, and the measurement is what switched it off: `make score
 * --ingest N` prefills corpus windows twice and prices the next token's loss, its greedy
 * choice and the head's gap, because teacher forcing steps one token at a time and a
 * one-token group has no grouped pass to recode - `make score` without `--ingest` cannot
 * see this walk at all. src/moe.c has the numbers; accuracy against a double reference on
 * the shapes bench_kern walks is reported there.
 *
 * Returns 0, or -1 for a type with no integer walk, or for a Q8_0 walk asked for one token row
 * (whose narrowest tile is a pair), having written nothing, so a caller can fall back to the f32
 * walk without a second type table. `me_gemv_i8_has_1` is how a caller that has to decide before
 * it starts writing asks the one-token question. */
int me_gemv_i8_t(me_type t, const void *restrict W, const me_i8panel *restrict a, int T,
                 float *const *restrict ys, long n_rows, long K, long ldd);
/* 1 when the dispatcher above has an integer walk for this type. */
int me_gemv_i8_has(me_type t);
/* 1 when it also has one for a group of a single token row, which is what a decode step's
 * expert walk is: one activation row against every row of the expert it routed to. The codebook
 * walks have a one-token form; the Q8_0 tile does not, because a pair is its narrowest form and
 * a remainder takes the pair's own last row with it. */
int me_gemv_i8_has_1(me_type t);

/* Re-coding weights from one on-disk type to another. The pair exists so that a
 * projection stored as Q8_0 can be read as IQ4_NL: the bytes per token are the
 * ceiling on this host (docs/DESIGN.md 1), and the smaller format already has a
 * kernel, so what was missing was the way in.
 *
 * me_dequant_q8_0 writes floor(n/32) blocks worth of f32 into dst.
 * me_quant_iq4_nl writes floor(n/32) blocks and returns how many it wrote; the
 * scale of each block is chosen by searching a grid of candidates against the
 * codebook, which is a cheaper rule than the reference quantiser's and is paid for
 * or not by the loss on real text (`make score`), not by a bound written here. Both
 * stop at the last whole block: every tensor this is used on has a row count that
 * is a multiple of 32, and a row is the unit a caller wants.
 */
void me_dequant_q8_0(const void *w, float *dst, size_t n);
size_t me_quant_iq4_nl(const float *x, me_block_iq4_nl *blocks, size_t n);
/* The same search with a Q8_0 block on the input side, so that a copy is made from
 * the bytes a file holds instead of through a float copy of the model. The block's
 * values are rebuilt as `d * q` - the product the walk that reads them reconstructs -
 * which makes the result bit-identical to handing `me_quant_iq4_nl` the dequantised
 * row, and `make fast` holds the two to that. `nblocks` blocks in, `nblocks` out. */
size_t me_quant_iq4_nl_q8_0(const me_block_q8_0 *blocks, me_block_iq4_nl *out, size_t nblocks);
/* me_dequant_q6_k writes floor(n/256) blocks worth of f32, rebuilding each value the
 * way the walk that reads it does, which is the same expression `me_dot_q6_k_ref`
 * accumulates (`make fast` races the two). The two encoders beside it are the same
 * rebuild fed to the codebook and the int8 search, so a copy of a 6-bit matrix made in
 * another format is that matrix's values re-rounded and not a different reading of it. */
void me_dequant_q6_k(const void *w, float *dst, size_t n);
/* The int8 counterpart of me_quant_iq4_nl: floor(n/32) blocks, each with the fp16 scale
 * that minimises that block's own squared error over the two scales it could pick. */
size_t me_quant_q8_0(const float *x, me_block_q8_0 *blocks, size_t n);
size_t me_quant_iq4_nl_q6_k(const me_block_q6_k *blocks, me_block_iq4_nl *out, size_t nblocks);
size_t me_quant_q8_0_q6_k(const me_block_q6_k *blocks, me_block_q8_0 *out, size_t nblocks);

/* Bandwidth probe over an existing mapping. */
double me_measure_read_bw(const void *p, size_t n, int nthreads);

/* ------------------------------------------------- layer elementwise primitives
 *
 * The work a step does on activations rather than on weights: the grouped
 * RMSNorms the hyper-connections and the per-head norms need, the sigmoid that
 * gates them, and the two stream mixers. Kept as fused primitives because the
 * widest of them reads two 40 KiB vectors and writes a 10 KiB one, and the
 * unfused version of the same expression costs 2.5x the memory traffic at every
 * one of the 96 call sites per token. Error against libm and against a double
 * reference is what `make fast` reports.
 */

/* out[i] = 1/(1+exp(-x[i])). ~1e-6 worst error against libm over the range the
 * model produces; saturates rather than overflowing at the extremes. */
void me_sigmoid(const float *x, float *out, long n);

/* n_groups independent RMSNorms of `width` consecutive floats each, scaled
 * element-wise by gamma. gamma_stride is the distance between one group's gamma
 * and the next: 0 means one shared gamma, which is what ssm_norm (128 entries,
 * 48 heads) and attn_q_norm (256 entries, 24 heads) are, while hc_*_norm is
 * 10240 entries for four streams and so passes `width`. The reduction is per
 * group by definition - flattening it is a different model. */
void me_rms_norm_grouped(const float *x, const float *restrict gamma, long gamma_stride,
                         float *out, long width, int n_groups, float eps);

/* mixed[j] = mean over streams of xn[s][j] * sigmoid(gate[s][j]). */
void me_stream_gate_mean(const float *restrict xn, const float *restrict gate,
                         float *restrict mixed, long width, int n_streams);

/* res[s][j] += y[j] * 2*sigmoid(inject[s]), the hyper-connection's combine step:
 * one vector broadcast over the streams, each with its own scalar. */
void me_stream_inject_add(float *restrict res, const float *restrict y,
                          const float *restrict inject, long width, int n_streams);

/* The same block primitives the reference uses, each matching one op it uses:
 * silu and silu(g)*u (the expert MLP), softplus in the form log1p(exp(-|x|)) +
 * max(x,0) that cannot overflow for large positive x, and the GDN q/k norm,
 * which divides by max(||x||_2, eps) - no width in the denominator, epsilon
 * flooring the norm instead of sitting under the root, so it is not RMSNorm and
 * must not share its code path with it. */
void me_silu(const float *x, float *out, long n);
void me_silu_mul(float *h, const float *g, const float *u, long n);
void me_softplus(const float *x, float *out, long n);
void me_l2_norm_grouped(const float *x, float *out, long width, int n_groups, float eps);
/* The same normalisation with epsilon under the root instead of flooring the
 * norm: x / sqrt(sum(x^2) + eps), which is what the reference's
 * scale(rms_norm(x, eps/n), 1/sqrt(n)) reduces to. The two differ by ~1e-12 at
 * any magnitude this model reaches, so only the shape of the code path
 * distinguishes them. */
void me_l2_norm_grouped_under(const float *x, float *out, long width, int n_groups, float eps);

/* Partial rotary: n_dims of a head's dimensions rotate, the rest are copied.
 * init() builds the n_dims/2 (cos,sin) pairs for one position, with
 * theta_p = pos * base^(-2p/n_dims) accumulated by repeated multiplication;
 * apply() rotates split-half pairs (p, p + n_dims/2) in place at the start of
 * each of n_heads rows `stride` elements apart. Split-half is what this
 * checkpoint's rope metadata means - see the note in src/layer.c. */
void me_rope_init(float *cs, long n_dims, long pos, float theta_base);
void me_rope_apply(float *restrict v, long n_heads, long stride, long n_dims,
                   const float *restrict cs);

float me_dot(const float *restrict a, const float *restrict b, long n);
void me_axpy(float *restrict y, const float *restrict x, float a, long n);
/* The same two against a q8_0 row: one absolute-maximum scale for the whole row
 * and one byte per value. A quantized key/value cache is read about two thousand
 * rows per query per full-attention layer and written once per token, so what a
 * row costs in bytes is what the cache is made of, and these two are where those
 * bytes turn back into numbers. `me_quant_q8_row` is the write side. A row whose
 * widest value is zero, not a number, or infinite comes back as zeros: the
 * non-finite counters are upstream of this, where the value still exists. */
float me_dot_q8(const float *restrict a, const int8_t *restrict q, long n);
void me_axpy_q8(float *restrict y, const int8_t *restrict q, float a, long n);
void me_quant_q8_row(const float *src, int8_t *dst, float *scale, long n);

/* One KV group's walk over the selected cells, softmax carried inside the walk.
 *
 * A query head's pass over the selection is one key row and one value row per
 * cell, and `n_q_heads` query heads share a KV head - twelve ways at this
 * checkpoint - so walking the selection once per query head reads every row of it
 * twelve times to produce twelve answers that were available from one pass. This
 * is the one-pass form: the cells of one chunk, the `per` query heads of one KV
 * group inside the cell loop, and the exponent base and sum of weights updated as
 * each score is produced, so no score ever reaches memory. That is what the
 * flash-attention shape means on a machine with no tensor cores - not different
 * arithmetic, but never letting a row that was just read go cold before every head
 * that wants it has had it - and it removes both the twelvefold gather and the
 * score array the head-at-a-time form needs.
 *
 * One pass over the selection is only `nkvh` units of work and a decode step has
 * twenty cores to fill, so the selection is chunked: call once per chunk with
 * `sel` narrowed to that chunk, then combine the partials with me_attn_combine.
 * A chunk's accumulator is unnormalised and its exponent base is its own, which is
 * what lets the combine happen in any order and on any thread.
 *
 * `sel` belongs to the caller and ascending is what makes the walk a stride the
 * hardware prefetcher can follow instead of a random touch of 512-byte rows.
 * Accumulation therefore follows the address order rather than the order the
 * indexer's heap produced, which is a reassociation of an exp-weighted sum: it
 * agrees with the head-at-a-time form to ~1e-6 relative, not bit for bit. */
typedef struct {
    const float *q;        /* `per` query heads of one KV group, head_dim apart */
    const int8_t *kd, *vd; /* the q8_0 cache, one byte per value; NULL with the f32 cache */
    const float *kc, *vc;  /* the f32 cache */
    const float *ks, *vs;  /* one scale per KV head of one cell: ks[cell*sstride + kv_head] */
    const int *sel;        /* the cells this chunk walks */
    float *y;              /* out: per*head_dim accumulator, unnormalised */
    float *m, *l;          /* out: per exponent base and sum of weights */
    int nsel;              /* cells in sel */
    int per;               /* query heads sharing this KV head */
    int hd;                /* head_dim */
    int krow;              /* bytes (q8) or elements (f32) from one cell's row to the next */
    int kv_head;           /* which head of the row this group reads */
    int sstride;           /* n_kv_heads: the scale row's stride */
    int q8;
    int exp2;              /* the cell's `per` weights through one eight-wide exp2
                            * instead of `per` libm calls; see ME_EXP2_SIMD. Zero is
                            * what every caller carried before it existed, and it is
                            * the same `expf` on the same number. */
    float scale;           /* 1/sqrt(head_dim) */
} me_attn_unit;

void me_attn_walk(const me_attn_unit *u);
/* The blocked form of the same walk (ME_ATTN_BLK, default on): the same operations on every
 * output element in the same order, so the same bytes, with key and value rows widened once
 * per three heads and once per eight cells instead of once per head (ideas.md §7.37). */
/* The indexer's rectified block scores for blocks [lo, hi): out[b] = scale * sum over heads
 * of max(0, me_dot(iq_h, pool_b)), the same floats as that loop, four heads against two
 * blocks at a time (ME_IDX_FAST, default on). */
void me_idx_scores(const float *iq, const float *pool, int nih, int id, float scale, long lo,
                   long hi, float *out);
void me_idx_set_fast(int on);
/* The same over pooled keys stored as IEEE halves (ME_IDX_F16). */
void me_idx_scores_h(const float *iq, const void *pool, int nih, int id, float scale, long lo,
                     long hi, float *out);
void me_attn_set_blk(int on);
int me_attn_get_blk(void);

/* Fold a head's chunk partials into its output: out = sum(y_i * exp(m_i - M)) /
 * sum(l_i * exp(m_i - M)) with M the highest of the partials' exponent bases.
 * Partials are `nparts` accumulator rows `ystride` floats apart, with their bases
 * and sums `pstride` floats apart, so one call can take the chunks of one head out
 * of a units-by-heads accumulator. A head whose every partial saw no cells comes
 * back as zeros. */
void me_attn_combine(const float *py, long ystride, const float *pm, const float *pl,
                     long pstride, int nparts, int hd, float *out);

/* ----------------------------------------------------------------- tokenizer
 *
 * Byte-level BPE built from the checkpoint's own tokenizer.* metadata: the
 * vocabulary, the merges with their ranks, the token_type array that marks
 * control tokens, and tokenizer.ggml.pre for the pre-tokenizer. Encoding is
 * lossless for any input, so decode(encode(s)) == s always holds. */

typedef struct me_tok me_tok;

/* Returns NULL with a reason in err when the file's tokenizer is missing or is
 * a scheme this build does not implement. */
me_tok *me_tok_open(me_model *m, char *err, size_t errn);
void me_tok_close(me_tok *t);

long me_tok_n_vocab(const me_tok *t);
int me_tok_eos(const me_tok *t);
int me_tok_bos(const me_tok *t);
int me_tok_is_special(const me_tok *t, int id);

/* Token ids of text. Returns how many were produced, or -1 if text is NULL, the
 * ids array is too small (nothing partial is left behind) or allocation failed.
 * max_ids may be 0 with ids == NULL to just count. */
long me_tok_encode(const me_tok *t, const char *text, int *ids, long max_ids);
/* How many ids encode() would produce, without storing them. */
long me_tok_count(const me_tok *t, const char *text);

/* Text for ids. Like snprintf: returns the length that would have been written
 * and always NUL-terminates when cap > 0. Ids outside the vocabulary are
 * skipped rather than guessed at. */
long me_tok_decode(const me_tok *t, const int *ids, long n, char *out, size_t cap);

/* One-line summary of what was loaded, for --report and benches. */
void me_tok_describe(const me_tok *t, char *buf, size_t n);

/* --------------------------------------------------------------------- MoE
 *
 * 512 routed experts, 10 active per token. The pipeline exists for two
 * reasons, and neither is the byte count: reading 10/512 of the pool is
 * already the minimum, so the win available here is latency and locality.
 *
 *   - two phases instead of ten per-expert serial passes, so all 20 cores
 *     stream 10 experts at once instead of two cores streaming one
 *   - slicing the work by (expert, row) in flattened order, which keeps every
 *     thread inside at most two experts and therefore inside a handful of
 *     DRAM pages rather than ten
 *
 * Software prefetch is not on that list because it lost: bench_moe measured it
 * as a 6-67% regression against issuing none, and warming the selected experts
 * ahead of the pass was noise at best.
 *
 * One me_moe drives one inference at a time: the scratch is shared, and the
 * decode loop is bandwidth-bound anyway, so a mutex in front of it costs
 * nothing. See me_serve for how requests are serialised.
 */

typedef struct {
    int32_t expert; /* index in [0, n_experts) */
    float   weight; /* routing weight after renormalisation */
    float   logit;  /* raw router logit, for metrics */
} me_route;

typedef struct {
    /* Flat (experts, N, K) weights: expert e's matrix starts at
     * base + e * stride. No gather, no repack, no copy. */
    const void *gate, *up, *down;
    long gate_stride, up_stride, down_stride; /* bytes between experts */
    me_type t_gate, t_up, t_down;
    const float *router; /* f32 (n_experts, K) */
    /* Optional bfloat16 shadow of the same matrix, built by the caller with
     * me_bf16_from_f32(). The router is read in full for every token, so it
     * costs 240 MiB of the 5.44 GiB step at f32 and 120 MiB here. Measured, not
     * guessed: over 96000 real layer-token pairs of the real routers, the bf16
     * shadow selected the same 10 of 512 in every single one (0 differing sets,
     * 0 differing slots) - see the "Router width" block of `make route`.
     * Selection is therefore allowed to read the shadow; the mixing weights are
     * not, which is what me_moe_route does with both pointers set. */
    const void *router_bf16;
    long n_experts;      /* 512 */
    long N;              /* expert width (640) */
    long K;              /* hidden size (2560) */
    int  top_k;          /* 10 */
    int  n_threads;      /* 0 = the pool's size, which me_moe_create's own thread
                          * table argues for; --threads N caps it */
    /* Non-zero keeps the grouped multi-row pass on T single-row kernel calls even for a
     * type that has a shared-dequant kernel (me_gemv_multi_ptrs_t). Grouping shares an
     * expert's *bytes* either way; this says whether it also shares the dequantisation
     * of them, which is a different order of summation (include/me.h,
     * me_gemv_iq3_s_multi) and therefore something a measurement has to have decided.
     * Zero shares it. */
    int  no_shared_multi;
} me_moe_desc;

typedef struct me_moe me_moe;

me_moe *me_moe_create(const me_moe_desc *d); /* NULL + errno on failure */

/* An IQ4_NL copy of the pool's three matrices, laid out like the file's - expert e's gate
 * at gate + e * N * (K/32) blocks, its down at down + e * K * (N/32) - for a decode step to
 * read instead of the file's rows: half the bytes of Q8_0 experts, walked by the one-token
 * integer kernel. The caller owns the bytes. A chunk keeps reading the file's rows. */
void me_moe_set_decode_copy(me_moe *m, const void *gate, const void *up, const void *down);
void me_moe_set_decode_on(me_moe *m, int on);
int me_moe_get_decode_on(const me_moe *m);

/* A per-row int8 copy of the three matrices - expert e's gate rows at gate + e * N * K bytes
 * with one float scale each at gate_s + e * N, its down rows at down + e * K * N - for a
 * chunk's grouped pass: the largest multiple of four of a bucket's rows walk it three weight
 * rows to one activation load (me_gemv_q8_0_flat_i8), the rest the per-block walk. Needs the
 * row-scaled panel (me_i8_rowscale); a step is not affected. */
void me_moe_set_flat(me_moe *m, const int8_t *gate, const float *gate_s, const int8_t *up,
                     const float *up_s, const int8_t *down, const float *down_s);
void me_moe_set_flat_on(me_moe *m, int on);
int me_moe_get_flat_on(const me_moe *m);
void me_moe_destroy(me_moe *m);

/* Router logits for one token: dense (n_experts, K) . x, row-split across the
 * pool, from the bf16 shadow when the descriptor carries one and from f32
 * otherwise. At 512 x 2560 the row is read whole for every token, so this is
 * 240 MiB per token at f32 and 120 MiB at bf16 - the largest single saving
 * available on the dense side, and the reason the two paths are kept side by
 * side rather than one replacing the other. */
void me_moe_router(const me_moe *m, const float *x, float *logits);

/* T tokens' logits in one pass over the router. Token t's activations are
 * x + t*x_stride and its logits are logits + t*logits_stride, and the result is
 * byte for byte me_moe_router called once per token: the walk is row-split, and
 * every kernel it uses finishes one output row from one row of weights, so
 * sharing the pass moves the arithmetic, it does not change it. What it saves is
 * the repeated read of the router, which is the whole row for every token, and
 * T-1 dispatches per layer. */
void me_moe_router_multi(const me_moe *m, const float *x, long x_stride, float *logits,
                         long logits_stride, int T);

/* Round-to-nearest-even f32 -> bf16, for the router shadow. */
void me_bf16_from_f32(const float *src, void *dst, size_t n);

/* Top-k by logit with softmax renormalisation (weights sum to 1). Returns the
 * number selected, which is desc.top_k unless fewer experts exist. */
int me_moe_select(const me_moe *m, const float *logits, me_route *out);

/* me_moe_router + me_moe_select in one call, and when the descriptor carries
 * both router widths, the k winning rows are re-read at f32 so the renormalised
 * weights are exactly the f32 router's while only the picks came from the
 * shadow. `logits` needs room for n_experts floats and belongs to the caller,
 * because a forward pass already owns one per layer in flight. */
int me_moe_route(const me_moe *m, const float *x, float *logits, me_route *out);

/* The refinement me_moe_route applies, on its own, for a caller that did the
 * router and the top-k itself: re-read the k winning rows at f32 and renormalise
 * `routes` from them, so mixing weights never inherit the shadow's mantissa.
 * Routes keep the order me_moe_select left them in. Does nothing when the
 * descriptor carries one router width. */
void me_moe_refine(const me_moe *m, const float *x, me_route *routes, int k);

/* Multi-row form of the same thing: T rows of activations with stride x_stride
 * and T x k routes, refined across the pool in one dispatch. Same per-row
 * arithmetic, so a chunk and a token fed alone cannot disagree. */
void me_moe_refine_rows(const me_moe *m, const float *x, long x_stride, me_route *routes,
                        int k, int T);

/* y[K] = sum over selected experts of weight * down(silu(gate.x) * up.x).
 * routes must come from me_moe_select against the same logits. */
void me_moe_forward(me_moe *m, const float *x, const me_route *routes, int n_routes, float *y);

/* Grouped multi-row form of the same pass: x holds T activations with stride
 * x_stride, y holds T outputs with stride y_stride, and routes holds T x
 * routes_per_row entries (row t, choice i at routes[t*routes_per_row + i]).
 *
 * The point is bytes, not flops. Grouped by expert, one read of an expert
 * serves every row that chose it, so the step reads the *distinct* experts of
 * the window instead of T*top_k of them, and the routed-expert share of the
 * per-token budget falls by the overlap factor. This is the technique Strata
 * documents as "the rows of each expert are read once for all of its tokens",
 * and it is what makes an MTP verify window or several concurrent
 * conversations cheaper per token than a single stream.
 *
 * y is written for every row. Because the down outputs are summed per thread
 * over expert buckets rather than over the serial route list, the order of the
 * floating-point additions differs from me_moe_forward: results agree to
 * ~1e-6 relative, not bit for bit. Where the expert type has a shared-dequant
 * kernel the pass also takes it, so one dequantisation of a row serves every row
 * of the bucket that chose that expert; that moves the block scale onto the weight
 * before the first multiply, which is a second reassociation of the same size and
 * the reason desc.no_shared_multi exists. T == 1 defers to me_moe_forward. */
void me_moe_forward_multi(me_moe *m, const float *x, long x_stride, const me_route *routes,
                          int routes_per_row, int T, float *y, long y_stride);

/* The same grouped pass as three items instead of three dispatches, for a caller
 * that would rather run them in a graph it owns (`me_pool_run_items`) than one
 * thread at a time. `me_moe_multi_begin` is everything a pass decides once - that
 * the grouped form applies at all, how its rows sorted into buckets, what the
 * routing statistics say about it - and it leaves the pass standing in the moe
 * object, so one grouped pass per moe object may be in a graph at a time, which is
 * what a layer has.
 *
 * Returns 1 when the three items are ready; 0 when the grouped form does not apply,
 * which is the caller's cue to do what me_moe_forward_multi does in that case (one
 * pass per row); and 2 when the pass is already over, which is how a route list
 * with nothing in it is answered with zeroes - y is written, and no item may run.
 *
 * Item 0 walks the gate and up rows of every bucket, item 1 its down rows, item 2
 * sums the per-thread partials into y. Only item 0 has no predecessor: a caller
 * copying these into a graph sets 1 to depend on 0 and 2 on 1. All three want the
 * same `nthreads` - the partials of item 1 are counted by thread, and item 2 sums
 * them with however many it ran under - so a graph that gave item 1 fewer threads
 * than it declares would be reading partials nobody wrote. */
int me_moe_multi_begin(me_moe *m, const float *x, long x_stride, const me_route *routes,
                       int routes_per_row, int T, float *y, long y_stride);
void me_moe_multi_item(me_moe *m, int which, me_pool_item *out);
/* A decode step's routing, split so the router can share a dispatch: the router as an
 * item writing the moe's own logits, then (on the caller, after that dispatch) the top-k
 * and the f32 refine. me_moe_step_begin returns how many routed items the caller adds with
 * me_moe_step_item (gate/up, down, reduce: 3), or 0 when `y` is already the answer.
 * The items hand rows out from a cursor and sum per-route partials in route order, so the
 * answer does not depend on which thread walked what (src/moe.c). */
void me_moe_step_router_item(me_moe *m, const float *x, me_pool_item *out);
int me_moe_step_begin(me_moe *m, const float *x, me_route *routes, float *y);
void me_moe_step_item(me_moe *m, int which, me_pool_item *out);
/* ME_MOE_DYN: the grouped pass's gate/up handed out from a cursor, and its down summed
 * deterministically - a unit owns output rows of every bucket and adds them in bucket order,
 * with no per-thread partials to reduce (ideas.md §7.35). */
void me_moe_set_dyn(me_moe *m, int on);
int me_moe_get_dyn(const me_moe *m);

/* Whether the grouped expert pass recodes the vector it multiplies with to int8 and walks
 * the experts with the integer forms above. It ships on, and ME_I8_MOE=0 is the way back:
 * the walk is worth 1.10x of a step, and ideas.md 7.13 measured the expert stage's whole
 * remaining headroom - walked with nothing expert about it - at 1.2-1.6x, so what this is
 * traded against is no kernel and not a safer one. What it charges is on the same record
 * rather than negotiable: 1.10 nats mean and 4.69 worst on the loss of the token that
 * follows a window, greedy choice moved once in five, `bench_score --ingest 5`; src/moe.c
 * has the numbers. A setter because the honest A/B of the two walks is one load of a
 * checkpoint with the switch thrown between passes, not two loads. Negative asks the
 * environment again, which is the way back a bench that toggles it between legs wants. */
void me_moe_set_int8(int v);

/* What the engine will actually do, resolved against the environment. A bench that marks
 * one leg "(default)" has to ask this instead of reading ME_I8_MOE itself: the default and
 * the environment stopped being the same question when the walk shipped on. */
int me_moe_int8(void);

/* How the two grouped tasks cut the expert stage. Level 0 is an equal share of the
 * (bucket, output row) *count*. Level 1 is an equal share of what the stage *costs*: one
 * walk of an expert's weight rows costs about the same for one token row as for a chunk of
 * them and about one more chunk per chunk past that, so a bucket of forty is several
 * buckets of two while counting as exactly one unit, and a thread that drew the fat ones
 * leaves the rest waiting. Level 2 charges each thread's share by its core class as well
 * (the kernel's cpu_capacity, 1011 against 783 on this host), which is the right
 * denominator for this one dispatch and the wrong one for every byte-bound stage in the
 * engine - src/mem.c has the record of applying it engine-wide.
 *
 * Both level 1 and level 2 are a function of the bucket histogram and the machine, never
 * of which thread got somewhere first, so a chunk splits the same way every time it is
 * run. ME_MOE_BAL_DEFAULT is what ships, ME_MOE_BAL=0 is the way back, and `make moe`
 * A/Bs all three against the same routing draws at four router skews. */
#define ME_MOE_BAL_DEFAULT 1
void me_moe_set_balance(int v);
int me_moe_balance(void);

/* A thread's share of a stage whose cost is arithmetic rather than bytes, relative to a
 * mean of 1 for the threads the caller names: 1.15 against 0.89 on this host's eight
 * performance and twelve efficient cores. Zero means the kernel publishes no such score, or
 * the caller named more threads than the pool has, and a caller that gets 0 divides the work
 * as it would have without asking. See src/mem.c for why this is asked by one stage and not
 * applied by me_slice. */
double me_cpu_weight(int tid, int nthreads);

/* --------------------------------------------------------------- PLE gather */

/* The n-gram per-layer embedding of docs/ARCH.md 6.2. Sixteen rows of 160
 * IQ4_NL elements - 90 bytes, five blocks - are the layer-1 embedding input:
 * heads 0..7 hash the bigram, heads 8..15 the trigram, each row indexed by
 * mixed % head_vocab_sizes[head] + head_offsets[head].
 *
 * Those 1440 bytes are nothing in the 5.44 GiB a token reads, and they are the
 * only part of a token that is pure latency: sixteen lines in sixteen distant
 * pages of a 26.8 GiB table, so sixteen page walks and sixteen cold fills on the
 * critical path. Hence the three things this does: sort and dedupe the sixteen
 * ids before touching memory, let the caller issue them at token-id time and
 * collect before layer 1, and cache rows across tokens. */
typedef struct me_ple me_ple;

typedef struct {
    const char *tensor;    /* default "per_layer_token_embd.weight" */
    long long cache_rows;  /* rows kept between tokens, 0 = 1<<20 */
} me_ple_desc;

typedef struct {
    unsigned long long rows;       /* row slots produced */
    unsigned long long distinct;   /* rows actually fetched, after dedup */
    unsigned long long cache_hits; /* rows served from the row cache */
} me_ple_stats;

me_ple *me_ple_create(me_model *m, const me_ple_desc *d, char *err, size_t errlen);
void me_ple_destroy(me_ple *p);

int me_ple_heads(const me_ple *p);         /* 16 */
int me_ple_head_dim(const me_ple *p);      /* 160 */
int me_ple_width(const me_ple *p);         /* 2560 = heads * head_dim */
size_t me_ple_row_bytes(const me_ple *p);  /* 90 */
long long me_ple_table_rows(const me_ple *p);
/* The id that erases the window, from the file's own ple.eos_token_id. It is
 * not the tokenizer's end-of-sequence id: this checkpoint's metadata says
 * 248044 where the tokenizer's eos is 248046, so a caller that substitutes the
 * one for the other fills the window with a token the PLE hashes as ordinary. */
uint32_t me_ple_eos_token(const me_ple *p);

/* Row ids for the n-gram window ending at seq[i], following the rule the file
 * states: a predecessor EOS replaces itself and everything older, a missing
 * predecessor reads as EOS, and the token's own EOS does not cut its window.
 * Image positions must already hold ple.image_token_id in seq. */
void me_ple_rows_at(const me_ple *p, const uint32_t *seq, size_t i, long long *rows);

/* Fetch and dequantize rows into emb[heads * head_dim]. */
int me_ple_gather(me_ple *p, const long long *rows, float *emb);

/* The same work split so it can straddle the layers between choosing a token id
 * and needing layer 1: issue() resolves the ids and starts the loads, collect()
 * decodes. Pending tokens are a FIFO of depth 8; issue() returns -1 when it is
 * full, which means the caller is further ahead than the pipeline can cover. */
int me_ple_issue(me_ple *p, const uint32_t *seq, size_t i);
int me_ple_collect(me_ple *p, float *emb);
/* Forget everything still queued. A pending entry is one token's row ids, and a
 * queue that outlives the sequence it was issued for would answer the next
 * collect with the wrong token's rows - a finite wrong answer, which is the
 * expensive kind. Call it whenever the sequence is rewound or started over; an
 * ordinary chunk needs it never, because it issues and collects the same count. */
void me_ple_drain(me_ple *p);

void me_ple_get_stats(const me_ple *p, me_ple_stats *out);
void me_ple_stats_clear(me_ple *p);

/* Router + select + forward in one call; routes/n_routes may be NULL. */
void me_moe_layer(me_moe *m, const float *x, float *y, me_route *routes, int *n_routes);

/* Selection histogram, for load-balance reporting. Pointer is owned by the
 * me_moe and valid until it is destroyed. */
const uint64_t *me_moe_expert_hist(const me_moe *m, long *n_experts);
void me_moe_hist_reset(me_moe *m);

/* ------------------------------------------------------------ speculation */

/* A bandwidth-bound step costs the same for one token as for three, so the
 * MTP head is the only lever that moves the ceiling (docs/DESIGN.md 4). What
 * follows is the control loop around it: draft k tokens, verify all of them in
 * a single target pass, keep the longest agreeing prefix, and always take the
 * target's own token at the first disagreement. That last rule is what makes a
 * draft never change the *rule*: on the model's own arithmetic the emitted sequence
 * is exactly what plain greedy decoding produces, which is what bench_mtp checks
 * against a toy model and what `make spec` checks against a checkpoint started with
 * every ingestion fast path switched off. On the shipping settings it is not byte
 * equality that holds but fidelity: a row of a window is computed by the chunked
 * walk of the projections and a single token by the `T == 1` walk, which is the same
 * trade ingestion already makes and, over a greedy argmax, enough to part the two
 * trajectories at a near-tie.
 *
 * The engine is the caller's problem: me_spec_model is the smallest interface
 * that a real transformer and a test can both satisfy. (The checkpoint handle
 * is me_model, from the gguf section above - two different things.)
 */
typedef struct me_spec_model {
    void *ctx;
    long long vocab;
    /* One target pass over the `n` tokens starting at absolute position `pos`.
     * Writes the next-token logits of every position into `logits`, which is
     * n * vocab floats. Return 0 on success, non-zero to abort the request. */
    int (*verify)(void *ctx, long long pos, const int *toks, int n, float *logits);
    /* The same pass read one row at a time, and the reason `verify` is a function
     * pointer rather than a requirement: a target whose state can be put back
     * (src/forward.c's window) has no reason to walk the rows past the one that
     * disagreed, and every row it walks of a window it has already run costs a
     * walk of the output matrix. When this is set `verify` is not called, `logits`
     * is not written, and the loop calls `rewind` with the rows it read. Row `i`
     * means the same thing in both spellings, and a target that answers both is
     * answered identically - bench_mtp checks that it is. */
    int (*verify_row)(void *ctx, long long pos, const int *toks, int n, int i, float *logits);
    /* Called once a step when `verify_row` is set, with the number of rows the
     * step read: the sequence goes back to standing after `used` of them, which
     * is the position the next step's window starts at. */
    void (*rewind)(void *ctx, long long pos, int used);
    /* Draft up to k tokens following toks[0..n). Writes ids to out and, when
     * probs is not NULL, the probability of each drafted id under the draft
     * distribution (only that scalar is needed for the accept test). Returns
     * how many were drafted; 0 means "no speculation this step". */
    int (*draft)(void *ctx, long long pos, const int *toks, int n, int *out, float *probs, int k);
    /* Called once per emitted token, in order. Return non-zero to stop. */
    int (*emit)(void *ctx, int tok, int is_eos);
} me_spec_model;

typedef struct {
    int k;          /* draft length; 0 disables speculation entirely */
    /* Only the temperature is honoured here. The loop draws from the target's own
     * softmax (Gumbel-max, so the draft/target rejection test stays exact), and
     * top-k, the nucleus and min-p are properties of me_sampler_opts on the plain
     * path in src/engine.c, which is the one a checkpoint without MTP weights
     * takes. The two paths therefore agree exactly at temp 0 - bench_mtp asserts
     * that identity - and a checkpoint that grows an MTP head grows this with it. */
    float temp;     /* 0 = greedy */
    unsigned seed;
    long max_tokens;
    int eos;        /* token id that ends generation, or -1 */
    /* the plain sampler's filters (me_sampler_opts): verification draws from the same
     * filtered distribution, so a sampled request speculates exactly */
    int top_k;
    float top_p, min_p;
} me_spec_opts;

typedef struct {
    long steps;    /* target passes */
    long tokens;   /* tokens emitted */
    long drafted;
    long accepted;
    double tok_per_step;
    double accept_rate;
} me_spec_stats;

/* Decodes until eos, max_tokens, or a non-zero return from emit. Returns the
 * number of tokens emitted, or -1 if the model reported failure. `stats`, when
 * given, is zeroed before any of that, so a call that fails still leaves a
 * caller's counters readable rather than uninitialised. */
long me_spec_generate(const me_spec_model *m, const me_spec_opts *o, const int *prompt, int np,
                      me_spec_stats *stats);

/* ---------------------------------------------------------- n-gram drafter
 *
 * A drafter that reads no weights: an index of the n-grams already in the
 * sequence, and a proposal taken from wherever the longest tail of it last
 * ended. It exists because the target pass is bandwidth-bound, so the cost of
 * a step barely depends on how many tokens it verifies, and because the text a
 * coding agent produces is the most repetitive text this engine has ever been
 * shown - the same file comes back every turn, and the commands it runs repeat
 * within a session.
 *
 * Nothing here changes an answer. Every token it proposes goes through the
 * target's own verification (src/mtp.c), where the first disagreement emits the
 * target's token instead, so at temp 0 the output is the same sequence plain
 * greedy decoding would have produced and the drafter can only be slow. That is
 * also why it is not offered for sampled requests: a proposal has to carry its
 * own probabilities for the rejection test to keep the target's distribution,
 * and a count over a hash table is not a distribution.
 *
 * `me_draft_suggest` is the shape `me_spec_model.draft` wants and keeps itself
 * in step with whatever sequence it is handed, so a caller has no index to
 * maintain beside its own tokens. A tail shorter than three tokens is not
 * proposed at all (`ME_DRAFT_MIN` moves the line): the shortest tails are the ones
 * a chat template supplies twice, what they predict is the middle of an earlier
 * turn, and finding that out costs the target a row of a window.
 */
typedef struct me_draft me_draft;

typedef struct {
    long lookups;   /* steps a draft was asked for */
    long matched;   /* of those, steps that found the tail somewhere earlier */
    long drafted;   /* tokens proposed */
    double match_len; /* sum of matched tail lengths, for a mean */
    int longest;    /* longest tail ever matched */
} me_draft_stats;

/* The tail lengths to index. 0 for either is the default: 16 down to 2, which is
 * wide enough for a repeated command line and narrow enough to match a JSON list. */
me_draft *me_draft_open(int n_max, int n_min);
void me_draft_close(me_draft *d);
/* Forget everything. The index is a function of the sequence, so this is also the
 * only way to say "the next tokens are a different conversation". */
void me_draft_reset(me_draft *d);
int me_draft_push(me_draft *d, int id);
long me_draft_feed(me_draft *d, const int *ids, long n);
/* Propose up to k tokens following toks[0..n). Returns how many, 0 for "no
 * proposal", which is the common answer for a first token of something new. */
int me_draft_suggest(me_draft *d, const int *toks, long n, int *out, int k);
void me_draft_get_stats(const me_draft *d, me_draft_stats *s);
long me_draft_length(const me_draft *d);

/* ------------------------------------------------------------------ forward
 *
 * docs/ARCH.md section 6 in C: embeddings in, logits out, one sequence, one
 * token per call. A me_forward holds the tensor lookups, the state a running
 * sequence owns (gated-delta-net state, the two conv histories, the KV cache,
 * the indexer's raw and pooled keys) and every activation vector a step
 * touches; the model itself belongs to the caller and stays resident.
 *
 * The API is deliberately small because the state is not. A step is only
 * meaningful as the next token of the sequence the previous steps were the
 * first tokens of; reset() is what starts a new sequence, and one me_forward
 * drives one sequence at a time, for the same reason a me_moe does.
 */

typedef struct me_forward me_forward;

/* Places where the reference and the diagram disagree, or where the reference
 * itself is ambiguous and only held-out loss can settle it. Each bit selects the
 * alternative; a caller that leaves the word zero gets the committed reading,
 * which me_forward_open spells out rather than leaving implicit.
 *
 * They exist because a wrong one is indistinguishable at runtime: no NaN, no
 * crash, full speed, and a model that prints noise. `make score` sweeps them
 * against teacher-forced loss in one load, which is the only cheap way to tell
 * six hypotheses apart when a load costs four minutes.
 *
 * Measured on this checkpoint, teacher-forced over 32 tokens of text the reference
 * engine produced itself, against the reference's own per-token logprobs
 * (`tools/llama_logprobs.py`, `tools/cmp_oracle.py`): the committed reading scores
 * 3.5607 nats/token, matches the reference's argmax on 13 of 16 positions, and on
 * the seven positions the reference itself is confident about it is 0.442 nats
 * where the reference is 0.452, with the same argmax on all seven. It prints
 * fluent English. That is the state that settled GVA_MOD and the delta read-out
 * scale (`ME_VARIANT_GDN_NOSCALE` is worth 4.25 nats and half the top-1s).
 *
 * The other two bits are settled too, but only by the wide corpus: over 32 tokens
 * of prose `ME_VARIANT_PLE_PRENORM` looks 0.17 nats *better* than the committed
 * reading and skipping the PLE 0.04 better, and over 193 positions where the
 * reference is confident both are worse (0.333 and 0.367 against 0.292, with 184
 * and 181 of 193 top-1s against 189). `ME_VARIANT_L2NORM_ROOT` is indistinguishable
 * either way (0.292 both), so the reference's floored form is what ships. Nothing
 * is open now except the four confident positions out of 193 where the two engines
 * disagree, all of them positions the reference is barely sure of either. */
#define ME_VARIANT_GDN_GVA_MOD 1u /* value head h reads key head h % nk (ggml_repeat's
                                   * reading) instead of h / kdiv (einops "(h g)") */
#define ME_VARIANT_L2NORM_ROOT 2u /* x / sqrt(||x||^2 + eps) instead of ggml_l2_norm's
                                   * x / max(||x||, eps) */
#define ME_VARIANT_PLE_PRENORM 4u  /* the PLE conv reads the gated value before its norm */
#define ME_VARIANT_NO_PLE      8u  /* skip the PLE block entirely */

/* Not readings of the architecture: these switch a whole stage off, which is how
 * you find out whether a stage contributes anything at all. A pass that is wrong
 * in one block is not distinguishable at the loss from one that is wrong in all
 * of them - both are nonsense - but they are very distinguishable by the loss
 * being *identical* when one of them is removed. Diagnostic only: nothing
 * production passes these, and `--variants 0x1,0x11,0x21,0x41` is what they are
 * for. */
#define ME_VARIANT_ABL_ATTN 0x10u /* the twelve QSA layers contribute nothing */
#define ME_VARIANT_ABL_GDN  0x20u /* the gated-delta-net layers contribute nothing */
#define ME_VARIANT_ABL_MOE 0x40u /* the routed and shared experts contribute nothing */

/* ggml_compute_forward_gated_delta_net_one_chunk ends the recurrence with
 * attn_data[j] = sum * (1/sqrtf(S_v)) - the delta read-out carries a head-width
 * scale. It cancels through the per-head RMS norm that follows the gated read-out
 * except through the epsilon under that norm's root, so it is not a no-op, and it
 * is small enough (1/11.3 at S_v = 128) that it has to be A/B'd rather than
 * assumed. This bit restores the pre-fix scale of 1. */
#define ME_VARIANT_GDN_NOSCALE 0x100u

/* Qwen4-35B-A3B against current llama.cpp: upstream's build_gdn_l2_norm is now
 * rms_norm(x, eps/n) / sqrt(n), which is x / sqrt(||x||^2 + eps) - the ROOT reading - and
 * with it the greedy text is llama.cpp's own, token for token (make score, make cmp). */
#define ME_VARIANT_DEFAULT     (ME_VARIANT_GDN_GVA_MOD | ME_VARIANT_L2NORM_ROOT)

typedef struct {
    int n_ctx;     /* cells one sequence may grow to (KV and indexer caches) */
    /* How many sequences this pass drives at once. 0 and 1 are one sequence, which
     * is every caller before batching and every buffer as it was sized.
     *
     * The caches do not grow with it: a pass opened with n_ctx cells and B sequences
     * gives each of them n_ctx/B of them, so B sequences share the bytes one was
     * going to have. That is the whole reason the field exists rather than a B-fold
     * allocation - at the 262144 cells this checkpoint was trained on, the key,
     * value and indexer caches are 12 GiB, and B copies of that is a host that does
     * not exist. What a shorter cell range costs a sequence is its own context
     * length, and nothing else.
     *
     * The recurrences are replicated and not split, because they have no length to
     * share: the delta-net matrices and the two conv rings are ~216 MiB a sequence,
     * which is what one more sequence actually costs.
     *
     * A pass with B > 1 still answers one sequence at a time for everything that
     * goes through a chunk (me_forward_prefill_seq), and rows only meet each other
     * in me_forward_step_batch. */
    int n_seq;
    int n_threads; /* 0 = the pool's size */
    /* How many threads a walk of one token's worth of weights asks for, when that
     * is fewer than `n_threads`. A chunk is arithmetic-bound and wants every core
     * this pass has; a lone token reads a matrix once and is bound by the bus, and
     * one kernel's walk of that bus is fastest at 16 threads and not at 19 - 78.3
     * GB/s against 73.7, and 77.5 against 71.2 at the worst repetition of each
     * (`make gemv`). Inside the engine that reading is wrong, and by more than the
     * kernel gained: a step is 1.07x slower at 16 threads and 1.17x at 13, the same
     * load measuring `block_proj` at 34.38 against 29.72 ms/token and generation at
     * 10.66 against 11.27 tok/s (`make forward`'s width leg, ideas.md 7.26). The
     * default is therefore the pass width. 0 - that default - is what
     * ME_WALK_THREADS otherwise names. A request and not a reservation: the pool
     * answers a width it cannot fill by walking on the threads it has, and a width
     * above the pass width is clamped to the pass width. */
    int walk_threads;
    unsigned variant; /* ME_VARIANT_* bits, 0 = the committed reading */
    int profile;      /* nonzero: accumulate per-stage wall time into the diag */
    int kv_f32;       /* nonzero: keep the key/value cache in f32 instead of q8_0 */
    int attn_head_walk; /* nonzero: walk the selection once per query head, which is
                         * the form the one-pass-per-KV-group walk replaced. The
                         * default is the fused walk, so the field asks for the
                         * other one rather than for itself. */
    /* A draft head that arrived as its own file: one more decoder block, the nextn
     * fold in front of it, and the mixer and output rows behind it. When it is set,
     * the pass opens that block as one more layer - resident like every other weight
     * byte, its own place in the key/value and indexer caches, and never run by the
     * trunk's loop - and a caller can walk a row of it with me_forward_mtp_row.
     * NULL, the default, is a pass with no head: the same code, the same bytes, and
     * nothing extra resident. */
    me_model *mtp_model;
} me_forward_opts;

/* The stages a step is made of, timed separately when profile is on. Guessing
 * where a decode step goes costs more than measuring it: the byte budget says
 * the dense projections are half the token, and that is the one part already
 * running at the measured kernel rate.
 *
 * The attention/linear-attention block is timed as two stages and not one,
 * because chunked prefill makes them two different kinds of cost. `block_proj`
 * is the projections and the read-out: one walk of the weights for the whole
 * chunk, so a chunk of eight pays it an eighth as often as a decode does.
 * `block_core` is the recurrence - conv ring, delta rule, cache writes - and it
 * runs once per token no matter how the tokens are grouped. One bucket for both
 * is what let "the block stage is 47.8 ms" stand for a prefill number too: only
 * the part that amortizes got cheaper, and the split is what says by how much. */
enum me_forward_stage {
    ME_ST_EMBED, ME_ST_BLOCK_PROJ, ME_ST_BLOCK_CORE, ME_ST_HC_ATTN, ME_ST_HC_FFN,
    ME_ST_MOE, ME_ST_PLE, ME_ST_HEAD, ME_ST_LMHEAD, ME_ST_N
};

/* What a step says about itself. This exists because the common failure of a
 * forward pass is not an error: a wrong reduction axis or a rotary pair wired
 * the other way round runs at full speed, never produces a NaN, and is
 * nonsense. Non-finite counts and per-stage magnitude bands are the cheap half
 * of noticing that; the expensive half is perplexity, and these are what
 * `make forward` asserts on. */
typedef struct {
    long steps;
    long nonfinite; /* values that were NaN or +-inf, anywhere in a step */
    long over_ctx;  /* steps refused for want of cache */
    float max_abs_res;    /* widest hyper-connection stream value */
    float max_abs_block;  /* a token-mixer output before it is injected */
    float max_abs_logits; /* a logit */
    double step_seconds;  /* the most recent step, compute only; for a chunk, the
                           * whole chunk's, since the chunk is what was run */
    double stage_seconds[ME_ST_N]; /* accumulated over every step, if profile */
    double stage_macs[ME_ST_N];    /* multiply-accumulates those stages' walks
                                    * actually did, same condition. Divided by the
                                    * seconds above it is the rate a walk ran at,
                                    * counted from inside the stage rather than from
                                    * a tensor table someone hoped matched it. */
    /* The pool inside each stage, same condition (me_pool_stats): how many dispatches
     * it asked for, the wall they took, and the part of it the master spent waiting
     * for the slowest worker. A stage's seconds minus its pool seconds is serial. */
    long stage_disp[ME_ST_N];
    double stage_pool[ME_ST_N];
    double stage_tail[ME_ST_N];
    /* The attention layers' core, split (same condition): the prologue (cache writes,
     * norms, rotations, pooled index keys), the indexer (block scores and the top-k
     * selection) and the walk over the selected cells with its combine. The indexer is
     * the part that grows with the context (ideas.md §7.37). */
    double attn_pre_seconds, attn_idx_seconds, attn_walk_seconds;
} me_forward_diag;

/* Reads the checkpoint's shape and every tensor the pass needs, and refuses
 * with a sentence naming what is missing or the wrong type. Nothing is lazy:
 * a tensor that is absent is an error here, not a zero later. */
me_forward *me_forward_open(me_model *m, const me_forward_opts *o, char *err, size_t errn);
void me_forward_close(me_forward *f);
/* New sequence: state cleared, position 0. */
void me_forward_reset(me_forward *f);
/* Feeds `token` and writes the vocabulary-wide logits predicting the next one
 * into logits_out (room for me_forward_vocab floats). 0 on success, negative
 * when the sequence is full or the step produced a non-finite value. */
int me_forward_step(me_forward *f, int token, float *logits_out);
/* Feeds a prompt: n tokens, with the head and the probe heads run only for the
 * last one, whose logits go to logits_out (NULL to keep the state and the answer
 * to yourself). Everything a step updates - the recurrent state, the caches, the
 * position, the diagnostics - is updated for every token exactly as
 * me_forward_step would.
 *
 * What that costs in bits is one threshold and nothing else. With the projection
 * walk off (ME_PROJ_MB=0, or --proj-chunk -1 at engine start) the trunk a prompt
 * ends in is bit-identical to feeding it one token at a time, and `make forward`
 * asserts it at every boundary a chunk could end at. With the walk on - the
 * default, because it feeds a prompt 1.20x faster - a Q8_0 projection is summed in
 * a different order, and `make forward` asserts what a client can still check: the
 * same next token, and a worst-case logit move inside a tenth of the head's range.
 *
 * Either way it is not one step each: the tokens go through eight at a time, one
 * stage of a layer at a time, so a stage is entered once per chunk instead of once
 * per token, and the T calls one tensor needs run back to back, which is what keeps
 * its bytes from being read T times. Width on its own is scheduling and not
 * arithmetic - with the walk off, every width gives the same bits, which `make
 * forward` asserts - and ME_CHUNK overrides it, with ME_CHUNK=1 the
 * one-token-at-a-time walk, for A/Bing the two.
 * And what is not computed at all is the 497 MiB lm_head per token that has no
 * reader until the prompt ends. Returns the first non-zero me_forward_step code,
 * having fed the tokens before it. */
int me_forward_prefill(me_forward *f, const int *tokens, long n, float *logits_out);
/* The same two, for one sequence of a pass opened with n_seq > 1: sequence `s` of
 * that pass, in its own slice of the cells and its own copy of the recurrences.
 * With n_seq == 1 both are me_forward_step and me_forward_prefill, and `s` has to be
 * 0, which is what makes them the same walk rather than a second one. */
int me_forward_step_seq(me_forward *f, int s, int token, float *logits_out);
int me_forward_prefill_seq(me_forward *f, int s, const int *tokens, long n, float *logits_out);
/* The same with rows that are not token embeddings: row i takes `row_emb[i]` (the
 * trunk's width of floats) when it is non-NULL, at the rope position
 * row_pos[3i..3i+2] = (t, h, w), and `tokens[i]` is what the PLE window sees there -
 * ple.image_token_id for an image row. Every other row is the token it names, at one
 * past the largest position of the cell before it. A sequence that has taken such a
 * row reads every rope angle from its position table from then on (me_forward_mrope);
 * one that never has takes the arithmetic it always did. */
int me_forward_prefill_mm(me_forward *f, int s, const int *tokens, long n,
                          const float *const *row_emb, const int32_t *row_pos,
                          float *logits_out);
int me_forward_mrope(const me_forward *f, int s);
/* B sequences through the trunk in one walk of the weights: `tokens[s]` is the token
 * sequence s continues, and `logits_out + s * me_forward_vocab()` is the vocabulary
 * row predicting sequence s's next token. B is at most the pass's n_seq, and every
 * sequence advances by exactly one token, so a step of B rows is B tokens for the
 * price of one walk of the 5568 MiB a token reads - which is the only multiplier left
 * on a machine where a lone decode step already moves those bytes at 97 % of the
 * measured read ceiling (docs/DESIGN.md 1.2).
 *
 * What it shares, and what therefore does not come free, is every stage of a layer
 * that is a walk rather than a recurrence: the projections, the indexer's scores, the
 * output head, and - with expert grouping on - one bucketed expert pass over all B
 * rows. The recurrences stay one per sequence, because a delta-net state and a conv
 * ring belong to one sequence and no arithmetic crosses them.
 *
 * The rows go through the same chunk walks a wide prefill does, so they carry the
 * caveat me_forward_prefill documents: with the projection walk off
 * (me_forward_set_proj_chunk(f, 0)) and expert grouping off
 * (me_forward_set_moe_grouped(f, 0)) every row is bit-identical to that sequence's own
 * me_forward_step, and with both on - the shipping defaults - a Q8_0 projection and a
 * grouped expert walk reassociate across rows exactly as they do across the tokens of
 * a chunk. `make batch` asserts the first as a memcmp of B rows against B independent
 * passes and prices the second in nats over a corpus.
 *
 * Returns 0, or -1 when a row does not belong to a sequence with room for it. */
int me_forward_step_batch(me_forward *f, const int *tokens, int B, float *logits_out);
/* The same step with a row map: row t continues sequence `rseq[t]` and is answered at
 * `logits_out + t * me_forward_vocab()`. A server whose sequences finish at different
 * times cannot keep its live requests in the sequences 0..B-1, and copying a sequence's
 * 113 MiB of cache down a slot every time one of them stopped is a worse answer than
 * handing the step the map. Two rows of one call may not name one sequence, and a row
 * that names a sequence with no cell left for it fails the call the way
 * me_forward_step_batch does. With rseq[t] == t this is me_forward_step_batch. */
int me_forward_step_batch_rows(me_forward *f, const int *tokens, const int *rseq, int B,
                               float *logits_out);
/* Forget one sequence and nothing else: its cells, its recurrences, its PLE window and
 * its cursor, so the next conversation handed that sequence starts at position 0 of a
 * zeroed slice. me_forward_reset takes a pass down; this is the one a server calls
 * between two requests that share it, and it is what makes a batch of sequences a
 * serving thing rather than a benchmark thing. Must be called between steps. */
int me_forward_reset_seq(me_forward *f, int s);
/* Where sequence `s` is: tokens fed to it so far, out of the n_ctx / n_seq cells it
 * owns. `me_forward_pos` is sequence 0's and is unchanged. */
long me_forward_seq_pos(const me_forward *f, int s);
int me_forward_n_seq(const me_forward *f);
/* Chunk-progress hook for a prefill that takes minutes.
 *
 * An 11,758-token prompt is 1,470 chunks of eight tokens and about 860 s of
 * network, and a client sitting on the first byte of a stream cannot tell that
 * apart from a server that hung - crush gives up after 2 min of silence by
 * default. The hook runs on the generating thread, which is the thread that owns
 * the client, once a chunk has landed, with the tokens fed so far out of the
 * tokens this call was given; what it does with that (a keepalive, a progress
 * line) is its own affair. Non-zero abandons the rest of the prompt, which is how
 * a reader that went away during ingestion stops the engine instead of waiting
 * for it. Install before the call and clear it afterwards; it says nothing about
 * me_forward_step, which is called once per token anyway. */
typedef int (*me_progress_cb)(void *user, long done, long total);
void me_forward_set_progress(me_forward *f, me_progress_cb cb, void *user);
/* After every layer of a prompt chunk: tokens of the prompt that layer has carried, as a
 * fraction of the chunk (a count of work done, for a status panel; it cannot stop the
 * prompt, which only the chunk hook above can). */
void me_forward_set_progress_fine(me_forward *f, void (*cb)(void *user, long done, long total),
                                  void *user);

/* How big a projection has to be for a chunked pass to walk it once for the whole
 * chunk rather than once per token: a tensor of at least `bytes` goes through
 * me_gemv_multi_t, and 0 sends every projection through T ordinary calls.
 *
 * The default is 1 MiB, which in this checkpoint means every projection, because
 * the walk is the fastest setting this engine has for feeding a prompt: 384 tokens
 * of one prompt, both ways, in one load, measured 57.8 ms/token walked against
 * 69.1 ordered, which is 1.20x (`make forward` prints the pair, and §12 of
 * docs/DESIGN.md is the post-mortem of the comparison that used to say the
 * opposite).
 *
 * Also worth being explicit about, because it is not free the way width is: the
 * ordered form is bit-identical to one token at a time, and a Q8_0 tensor taken
 * through the shared walk reassociates (include/me.h, me_gemv_q8_0_multi). On this
 * checkpoint the worst move in a logit measured 1.6 against a head whose largest
 * logit was 16.9 over a 951-token prompt, 9 % of that - a different answer sometimes,
 * and not a rounding.
 * The default is the walk because ingestion is what the engine spends most of a
 * coding turn on; 0 is the way to ask for the exact bits, and setting it
 * mid-process is for measurement. `make prefix` is what shows what either setting
 * does to a turn that goes back to a stored boundary. */
void me_forward_set_proj_chunk(me_forward *f, size_t bytes);
size_t me_forward_get_proj_chunk(const me_forward *f);

/* Whether a chunk's projections recode the chunk's T activation rows to int8 once per
 * projection and walk the weights with a vector integer multiply-accumulate (the same
 * walks `me_moe_set_int8` puts under the routed experts) instead of dequantising every
 * 32 weights into floats. Unlike the threshold above this changes the number: the
 * activations become 7 bits and a scale per 32 values, so the leg that turns it on is a
 * measurement of speed *and* of loss, never of one alone. On by default; ME_I8_PROJ=0
 * is the operator's switch, and the panel is refused - the float walk taken - for a
 * token group below two, a K with ragged 32-value blocks, or a type with no integer
 * walk, which is every type except q8_0, iq4_nl and iq3_s. */
void me_forward_set_proj_i8(me_forward *f, int on);
int me_forward_get_proj_i8(const me_forward *f);

/* Whether a chunk's dense projections walk a second copy of their weights: the same
 * matrices requantised to one scale for a whole output row instead of one for every 32
 * values, which is what leaves `me_gemv_q8_0_flat_i8` with no scale exit inside its block
 * loop and lets three output rows share one load of the activation panel (ideas.md 7.18,
 * 1.84x of the walk `me_forward_set_proj_i8` selects at T=512 in isolation and 1.65x of it
 * in the engine, block_proj 1.77 against 2.92 ms/token at the width a chunk ingests at).
 *
 * The copy is staged during the open, in full, out of the bytes that are already resident,
 * and only when this was asked for at open with ME_I8_FLAT: 496 dense matrices and 3.3 GiB on
 * this checkpoint, which is the Q8_0 matrices less the routed experts and the embedding table.
 * An open that cannot afford it says so with the two numbers and goes on walking the Q8_0
 * blocks, so this is the one setting that can refuse - setting it on when the copies were never
 * staged leaves the getter answering 0, which is how a caller tells "never built" from "made no
 * difference". On by default: the head's answer to the prompt `make forward` walks moved
 * 6.9e-04 nats on the token the engine goes on to say, 10 % of its own range across its top 32
 * with the same next token; ME_I8_FLAT=0 is the way back.
 * It needs the row-scaled panel, and it is refused for a token group the tile does not
 * divide, which is the ragged tail of a prompt. */
void me_forward_set_flat_i8(me_forward *f, int on);
int me_forward_get_flat_i8(const me_forward *f);

/* Two IQ4_NL copies a decode step can read instead of the file's Q8_0 rows, priced in nats
 * by `make score` and `bench_decode --nll` before either is a default (README.md):
 * the output heads (ME_I4_HEAD; staged always, chosen per step) and the routed experts
 * (ME_I4_MOE; staged at open only when asked for, about half the experts' bytes again). */
void me_forward_set_head_i4(me_forward *f, int on);
int me_forward_get_head_i4(const me_forward *f);
void me_forward_set_moe_i4(me_forward *f, int on);
int me_forward_get_moe_i4(const me_forward *f);
/* The routed experts as per-row int8 copies for a chunk's grouped pass (ME_I8_FLAT_MOE):
 * ~31 GiB on Qwen4-35B-A3B Q8_0, staged at open when affordable. */
void me_forward_set_moe_flat(me_forward *f, int on);
int me_forward_get_moe_flat(const me_forward *f);
#ifndef ME_I4_DENSE_DEFAULT
#define ME_I4_DENSE_DEFAULT 0 /* ME_I4_DENSE: the dense rows' IQ4_NL copies for a step */
#endif
#ifndef ME_I8_FLAT_MOE_DEFAULT
#define ME_I8_FLAT_MOE_DEFAULT 0
#endif
#ifndef ME_I4_MOE_DEFAULT
#define ME_I4_MOE_DEFAULT 0
#endif

/* The same dense matrices a second time, this time in IQ4_NL, for the other end of the
 * width range. A chunk of one walks a matrix once, so its time is its bytes over the bus
 * and 4.5 bits a weight against 8.5 is nearly the two to one the byte ratio says
 * (ideas.md 4.1: 1.74x of the Q8_0 walk at T=1, 0.96-1.02x at the width a chunk ingests
 * at), and this copy is therefore read by `chunk_T == 1` and by nothing else - an
 * ingested token keeps walking the bytes it walked before. Staged at open with the flat
 * copies and refused with two numbers on a host that cannot afford them, so a getter
 * answering 0 distinguishes "never built" from "asked for and made no difference".
 * ME_I4_DENSE=0 is the way back; `make score`'s decode A/B is the price. */
void me_forward_set_decode_i4(me_forward *f, int on);
int me_forward_get_decode_i4(const me_forward *f);
/* The widest pass, in rows, that reads the IQ4_NL dense copy (ME_I4_MULTI). A verify
 * window and a batched step are a few rows, still a walk the bus pays for. */
#ifndef ME_I4_MULTI_DEFAULT
#define ME_I4_MULTI_DEFAULT 2
#endif
void me_forward_set_multi_i4(me_forward *f, int rows);
int me_forward_get_multi_i4(const me_forward *f);
/* ME_STAGE_PF: threads idle at a decode step's barriers pull the next stage's
 * weights toward the cache instead of spinning. */
#ifndef ME_STAGE_PF_DEFAULT
#define ME_STAGE_PF_DEFAULT 0
#endif
void me_forward_set_prefetch(me_forward *f, int on);
int me_forward_get_prefetch(const me_forward *f);
/* ME_STEP_FUSE: a decode step's independent walks - the four projections of a gated-delta
 * block, the five of an attention block, a mixer's down and inject, the router beside the
 * shared expert's gate and up, the routed experts beside its down - each share one dispatch
 * of the stage graph, and the routed experts take the grouped pass's one-token int8 walk. */
#ifndef ME_STEP_FUSE_DEFAULT
#define ME_STEP_FUSE_DEFAULT 1
#endif
void me_forward_set_step_fuse(me_forward *f, int on);
int me_forward_get_step_fuse(const me_forward *f);
/* ME_DYN_KB: a lone token's weight walk hands its rows out in chunks of about this many
 * KiB from an atomic cursor, so a core that is done takes more instead of waiting at the
 * barrier for the slowest; 0 is the fixed equal slice. Bit-identical either way: a row is
 * one kernel call on one thread. */
#ifndef ME_DYN_KB_DEFAULT
#define ME_DYN_KB_DEFAULT 64
#endif
void me_forward_set_dyn_kb(me_forward *f, long kb);
long me_forward_get_dyn_kb(const me_forward *f);
/* ME_I8_STEP: a lone token's dense walk recodes its input to int8 once per dispatch and
 * walks the IQ4_NL copy with the one-token integer form instead of the float kernel. */
#ifndef ME_I8_STEP_DEFAULT
#define ME_I8_STEP_DEFAULT 1
#endif
void me_forward_set_step_i8(me_forward *f, int on);
int me_forward_get_step_i8(const me_forward *f);
/* ME_CHUNK_DYN: a walk of several rows (a chunk, a verify window, a batched step) hands
 * its output rows out from a cursor as well; bit-identical, as for a lone token. Off on
 * Qwen4-35B-A3B: a chunk's walks are arithmetic-bound and evenly sized here, and the
 * cursor's handshake measured 1.015-1.019x slower in every one of fifteen loads
 * (bench_decode --arms ship,nocdyn --pp 1024, ideas.md Q5/Q9). */
#ifndef ME_CHUNK_DYN_DEFAULT
#define ME_CHUNK_DYN_DEFAULT 0
#endif
void me_forward_set_chunk_dyn(me_forward *f, int on);
int me_forward_get_chunk_dyn(const me_forward *f);
/* ME_ATTN_BATCH: a prompt chunk's attention as one selection dispatch and two per 32
 * tokens, instead of three a token (ideas.md 7.31); bit-identical to the per-token form. */
void me_forward_set_attn_batch(me_forward *f, int on);
int me_forward_get_attn_batch(const me_forward *f);
/* ME_ROWS_PAR: a prompt chunk's per-token loops (mixer norms and gates, the injection into the
 * streams and its diagnostics, the gated-delta gates and convolution, the attention prologue,
 * the router's top-k, the shared expert's gate) run across the pool; byte-identical (§7.33). */
void me_forward_set_rows_par(me_forward *f, int on);
int me_forward_get_rows_par(const me_forward *f);
/* ME_DELTA_SIMD: the gated delta rule with a unit's eight state rows walked together, eight
 * accumulators in flight instead of one (ideas.md §7.34); reassociates, priced in nats. */
void me_forward_set_delta_simd(me_forward *f, int on);
int me_forward_get_delta_simd(const me_forward *f);
void me_forward_set_moe_dyn(me_forward *f, int on);
int me_forward_get_moe_dyn(const me_forward *f);

/* Which dense matrices the copy above is refused to, as a mask of the classes below. A
 * copy is staged for every candidate matrix whatever the policy, so this is a reading and
 * not a second load: `make score` races the policies against each other in the load that
 * staged them. ME_I4_DENSE=all|lean|nohc|noedge|0 names the four of them worth naming;
 * "all" is what ships, and the two classes it can hold back are the hyper-connection
 * mixers and the trunk's first and last blocks (ideas.md 4.1, 7.23). */
typedef enum {
    ME_DCLASS_PLAIN = 0, /* an ordinary projection: the copy is always there for it */
    ME_DCLASS_HC = 1,    /* a hyper-connection mixer */
    ME_DCLASS_EDGE = 2   /* the trunk's first block and its last two */
} me_dense_class;
void me_forward_set_decode_tier(me_forward *f, int classes);
int me_forward_get_decode_tier(const me_forward *f);

/* The output head a third and fourth time. It is the one matrix a lone token walks whole
 * and only once, so its bytes are the largest single item in a decode step's bill, and on
 * this checkpoint it is a Q6_K matrix - the format whose walk this host is slowest at.
 * Both copies are staged whenever the head is Q6_K at all, whatever the setting below
 * says, because the A/B that decides between them (`make score`'s decode pass) walks all
 * three readings in the one load that staged them. A draft head opened with --mtp gets the
 * same two copies of its own output matrix - unless it is the same bytes as the trunk's,
 * which is the usual answer and then one pair of arenas serves both walks - because a
 * draft row walks it exactly once, which is what made it the next thing in a speculative
 * step after the step itself (ideas.md 7.23).
 *
 * Asking for a copy that was never staged leaves the getter answering ME_HEAD_STORED, so
 * a caller can always tell "never built" from "built and made no difference". */
typedef enum {
    ME_HEAD_STORED = 0, /* walk the head as the file wrote it */
    ME_HEAD_I4 = 1,     /* walk the IQ4_NL copy: 4.5 bits a weight */
    ME_HEAD_Q8 = 2,     /* walk the Q8_0 copy: 8.5, and a simpler walk */
} me_head_copy;

void me_forward_set_head_copy(me_forward *f, int which);
int me_forward_get_head_copy(const me_forward *f);

/* Whether a walk of more than one row of a head - a speculative verify window - reads that
 * copy as well as a lone row does. Several rows read the head once and multiply it T times,
 * which is the regime where a Q8_0 copy's 30 % extra bytes might count against the ALU they
 * save; `make head`'s arm says they do not, and a winning speculative pass goes 1.05x faster
 * with it, so this ships on. ME_I4_HEAD_WIN=0 turns it off; it is inert when
 * `me_forward_get_head_copy` says ME_HEAD_STORED. */
void me_forward_set_head_window(me_forward *f, int on);
int me_forward_get_head_window(const me_forward *f);

/* How many threads the walk of a lone token's weights asks for, and the same request after
 * the open. It is a scheduling question and nothing else: `gemv` hands each output row to
 * exactly one thread and that thread walks the row with one call to one kernel, so which
 * threads did the walking cannot change a bit of what any row sums to - which is what makes
 * this the one throughput knob in this file that is not priced in nats. `make forward`
 * asserts exactly that, at every width it races, byte for byte on a step's logits.
 *
 * The reason there is a choice to make is that a step is the bus and not the arithmetic:
 * 5568 MiB of weights read once, and one kernel's walk of that bus goes fastest with a few
 * of the pass's cores left out of the read (78.3 GB/s at 16 against 73.7 at 19 on the staged
 * weights themselves - ideas.md 7.26). Measured on a step instead of on a kernel, that
 * reading is 7 % the wrong way round, so the default is every thread the pass has. A chunk
 * is the opposite regime, arithmetic-bound at 205 GMAC/s, and keeps every thread the pass
 * has whichever way this knob is set: the chunk walk, the expert stage and the attention
 * pass are all untouched here.
 *
 * 0 to the setter is the pass width, which is the default, how it ran before there was a
 * choice, and how `ME_WALK_THREADS=full` starts an open. `--walk-threads N` names it on
 * both binaries. */
void me_forward_set_walk_threads(me_forward *f, int n);
int me_forward_get_walk_threads(const me_forward *f);

/* Whether a projection under the chunk walk's threshold (`--proj-chunk`, 1 MiB by default)
 * is asked of the pool once for the whole chunk or once for every token of it. It is a
 * scheduling question and nothing else: the walk of such a tensor is the same call to the
 * same kernel per token either way, and every kernel `gemv` reaches is a loop over output
 * rows, so a row's sum does not know which thread or which call walked it. `make forward`
 * asserts that on the logits of a chunk, byte for byte.
 *
 * The reason there is a choice is what is under that threshold: 180 of the projections this
 * checkpoint walks per token - a hyper-connection mixer's injection matrix (4 x 10240 f32,
 * 160 KiB, 96 of them), a gated-delta block's alpha and beta (48 x 2560 f32, 480 KiB, 72)
 * and an indexer's key projection (128 x 2560 bf16, 640 KiB, 12) - each read by every token
 * of a chunk. Asked once a token, a width-512 chunk therefore takes 92,160 barriers where the
 * walkable projections take one dispatch each, worth 0.47 ms of an ingested token at the 2.6
 * us a hot dispatch costs (`make pool`), and `make forward`'s leg measures 0.46 ms of it in
 * the stages and 0.58 ms/token of the wall (16.44 against 15.86, `/tmp/f39_wide.log`). A step
 * is one token and so one dispatch either way - 88.1 against 88.4 ms, the same step twice -
 * which is why this is an ingestion knob. Unset is the batch, `ME_SMALL_PROJ_BATCH=0` is the
 * per-token loop this shipped with, and 0 to the setter is the same thing. */
void me_forward_set_small_proj_batch(me_forward *f, int on);
int me_forward_get_small_proj_batch(const me_forward *f);

/* Whether the engine's two remaining transcendental hot spots approximate their
 * exponentials with the eight-wide exp2 src/layer.c has always used for its gates
 * (ideas.md §6.6) or with libm `expf`. Two spots, because they are the only ones
 * whose element count is worth a switch: a gated-delta block's per-head decay,
 * which 48 heads x 16 value rows x 36 layers asked of libm once a token apiece,
 * and one cell's `per` attention weights inside the fused walk.
 *
 * This is a change of arithmetic and not of scheduling: the approximation is
 * 3.5e-06 relative against libm's 1e-7, so `make fast` prices the error against a
 * double reference and `make forward`'s leg prices the nats. What it buys is a
 * per-element rate, 0.16 against 1.12 to 1.17 ns an element (`make fast`), on
 * element counts that are a rounding error of a step; the leg is what decides
 * whether that is a win at all. Unset is libm, `ME_EXP2_SIMD=1` is the
 * approximation, and 0 to the setter is libm again. */
void me_forward_set_exp2_simd(me_forward *f, int on);
int me_forward_get_exp2_simd(const me_forward *f);

/* The widest chunk of prompt tokens that shares one weight walk, and the width a pass
 * opens with. Two numbers because they answer different questions: the max is what the
 * chunk buffers are sized for and what a width sweep may ask for, the default is what
 * serving runs. Both are settled by the sweep in `make forward` (§12), and a wider
 * default than the max is refused rather than clamped in silence.
 *
 * 128 was the max because that is where the measured sweep stopped paying: 45.5 ms a
 * token at width 8, 41.1 at 16, 38.1 at 32, **34.7** at 64, 34.8 at 96, 35.3 at 128 -
 * one plateau and not three settings. It is 512 now because a plateau at the top of a
 * table is not a ceiling, and the byte model says the table ends too early: what a
 * chunk shares is a tensor's bytes, so the bytes an ingested token owes fall roughly as
 * 1/T, and the one part of this checkpoint that is 57 GiB wide is the routed experts - a
 * window of 16 dedupes 160 picks to 138 distinct of them, a window of 64 to 366 of 640,
 * a window of 512 to essentially all 512. Widening the window is the only lever that
 * moves that bill, and llama.cpp b12359 on this host against this file makes the size
 * of the lever plain: its prompt throughput, measured with its own batch defaults and
 * `-ngl 0 -t 20 -fa on`, is 38.8 tok/s at a 64-token batch, 49.5 at 128, 57.3 at 256
 * and 50.3 at 2048. Its ubatch is 512 - four times the ceiling this pass ran under
 * until now - which is most of its ingestion advantage; at an equal 64-row batch it is
 * also 1.36x ahead of this pass per token, and that part is a kernel and scheduling
 * question rather than a batch one.
 * Raising the ceiling costs buffer sizing and nothing else: the chunk scratch in
 * `src/forward.c` scales with it, `PLE_PENDING` is defined from it, and the grouped
 * expert pass grows its per-thread partials to `n_threads * T * K` per layer - at 512
 * that is 4.8 GB of expert partials over the 48 layers on this checkpoint, which is the
 * number to look at before going further than 512, not the 210 MiB of chunk scratch.
 *
 * The sweep has now measured past 128, and the default is the fastest width it found:
 * 92.2 ms a token at width 1, 45.6 at 8, 41.4 at 16, 37.2 at 32, 35.1 at 64, 33.4 at 96,
 * 33.1 at 128, 34.1 at 192, 32.2 at 256, 31.8 at 384, **31.1** at 512
 * (`/tmp/f9_wide.log`). It is not monotone - 96 read 33.4 and 192 read 34.1 across a
 * plateau, which is a run of a plateau rather than eight
 * settings - and it only pays at the top after one other thing was fixed: the same
 * sweep before the multi-row Q8_0 walk was re-tiled read 42.9 at 512, a 22 % penalty
 * for a wide chunk, because every weight row re-read the whole 512-token activation
 * panel. With the rows tiled to the L2 budget the panel is read once per tile and the
 * curve falls the way the byte model says it should. Both rows are `make forward`;
 * two earlier loads of this configuration read 30.9 and 31.4 in the 512 row, which is the
 * 1.6 % one load of this checkpoint is worth, and the ceiling stays at 512 because that is
 * as far as either has been measured. */
/* Measured at 1024 as well (ideas.md §7.35): 12.05 / 12.14 / 12.15 ms an ingested token at
 * 512 / 768 / 1024 over 4,096 tokens, because the integer expert walk re-decodes its weights
 * for every eight tokens of a bucket and a fuller bucket buys nothing until it does not.
 * Left at 512, which is also what keeps the chunk scratch where it was. */
#define ME_CHUNK_MAX 2048
#define ME_CHUNK_DEFAULT 2048
/* How many sequences one pass may drive at once (me_forward_opts.n_seq, and so how
 * many rows one step may feed). Eight because that is the point where the bytes a
 * decode step reads per token have fallen to the width a chunk is already ingested
 * at - 5568 MiB over 8 rows is 696 MiB a token, against the 76-79 GB/s the bus does
 * at - and because the row-parallel stages of a step have ME_CHUNK_MAX rows of
 * scratch either way, so nothing but the recurrent state grows with this. */
#define ME_MAX_SEQ 8
/* Whether serving groups the expert stage of a chunked prefill. Measured on, and the
 * size of the win is a function of the width it runs at: 46.8 -> 30.5 ms/token at
 * width 512 (1.53x), 46.3 -> 33.3 at 128 (1.39x), 46.1 -> 34.2 at 64 (1.35x), and
 * 46.7 -> 37.2 at 32 (1.26x) - `make forward` A/Bs all four on one load and prints each
 * (`/tmp/f9_wide.log`). Grouping reads the distinct experts of the window,
 * so the more rows in the window the more of them are already warm; at the shipping width
 * the stage it runs is half of an ingested token (14.56 ms of a 29.44 ms profiler sum),
 * which is the opposite of the ~15 % it looked like when the sweep stopped at width 16. */
#define ME_MOE_GROUP_DEFAULT 1

/* How many rows of a chunk one grouped expert pass covers. The chunk stays one chunk
 * for every other stage and for the router; the tile only decides how many rows share
 * a bucket, and therefore how many rows one walk of an expert's quantiser feeds. That
 * is the whole cost of the stage: the walk is once per eight rows of a bucket whether
 * the bucket holds nine of them or five, and at width 512 an expert averages ten routed
 * rows, so the second walk of it is nearly empty. Halving the rows a pass covers barely
 * changes what it reads (509 distinct experts at 256 rows against 512.0 at 512,
 * `/tmp/moe_t19.log`) while halving the number of walks per row, and `make moe` costs
 * that 8.9 % cheaper per token: 57.035 ms for 256 rows against 124.171 for 512, which is
 * 0.2228 ms per token per layer against 0.2425. Below that a pass stops paying for its
 * own barrier - 35.151 ms for 128 rows is 0.2746 per token.
 *
 * 0, the whole chunk, is what ships until the engine says otherwise. That curve is a
 * synthetic one (uniform routing, and a bucket that is therefore as even as the router
 * allows), and §7.2b is this repository's standing warning that the two readings of a
 * bucket question can disagree; `make forward` sweeps {0,128,256,384} against the real
 * router at the width it serves, four passes with the sweep order rotated so the
 * machine's drift cannot be read as a window, and the default moves to whatever wins
 * there. */
#define ME_MOE_TILE_DEFAULT 0

/* Whether the expert stage of a chunked prefill is one dispatch of a stage graph
 * (me_pool_run_items) instead of seven dispatches run one after another: the three
 * tasks of the grouped expert walk, the shared expert's three projections and the
 * silu between them. Four of those never needed to be ordered against the other
 * three - both halves read the same block output and write disjoint buffers - and
 * six hand-backs a layer is not free at nineteen threads (§7.8 priced one at tens
 * of microseconds against an ~800 dispatches a token). The grouped form runs the
 * two halves at once, which is the co-scheduling the record once dismissed on a
 * fixed thread split, and eats the tail of whichever of them finishes first.
 *
 * On, because `make forward` said so: it A/Bs the two against the same prompt on one
 * load, four passes with the legs alternating inside each, and the graph won all four
 * (22.89/22.50, 22.98/22.26, 22.85/22.50, 22.88/22.59 ms/token in `/tmp/f25_wide.log`,
 * 1.026x at the fastest of each, the expert stage 11.11 ms against 10.67) while leaving
 * the trunk byte for byte where the queued schedule left it. That last part is what took
 * two loads to get: the graph carries the chunk recode as items of its own now, because a
 * graph with no panel had no integer walk and was quietly a different arithmetic than the
 * schedule it was being measured against (`/tmp/f24_wide.log` printed that as a trunk that
 * was not the same bytes, and the 1.009x it replaced was the graph paying for the float
 * walk it fell back to). `ME_MOE_CO=0` is the way back. */
#define ME_MOE_CO_DEFAULT 1

/* How many prompt tokens share one walk of the weights: the width a chunked prefill
 * feeds through a stage at a time, clamped to 1..ME_CHUNK_MAX (above, which is also
 * what sizes the chunk buffers). The default is ME_CHUNK_DEFAULT unless ME_CHUNK says
 * otherwise, and a sweep is what settled it: 92.2 ms/token at width 1 against 45.6 at 8,
 * 41.4 at 16, 37.2 at 32, 35.1 at 64 and **31.1** at 512, with the projection walk on at
 * the shipping threshold (`make forward` prints the whole row). The row is monotone in
 * direction and noisy in detail - width 5 and width 6 measure the same, 96 reads 33.4 while
 * 128 reads 33.1 and 192 reads 34.1 - so what it supports is "wider keeps paying to about
 * 128 and again past 256" and not "384 beats 256". Every stage of a chunk schedules T rows
 * at once, so a wider chunk is
 * also a row that waits longer for the slowest recurrence in it, and that is the shape of
 * the plateau: the dense stages stop getting cheaper at about the point the recurrences
 * start getting dearer, and around width 64 the mixers are visibly slower again
 * (1.54 ms/token of hc_attn at width 16 to 2.13 at 64, back to 1.56 at 512, which no row
 * block fixes -
 * `make walk` is the instrument). Width is scheduling and not arithmetic, but only with
 * the walk off: a width-1 chunk never blocks a projection, so the widest chunk differs
 * from the narrowest by the reassociation above as well as by the scheduling. It is
 * settable for the same reason the walk is - one load, every width - and 1 is the ordinary
 * one token per weight pass walk. */
void me_forward_set_chunk(me_forward *f, int width);
int me_forward_get_chunk(const me_forward *f);
/* The widest chunk this build can run, which is the largest width
 * me_forward_set_chunk accepts rather than the width it opens with. A sweep needs to
 * be able to ask up to it without restating it from the engine's private macro. */
int me_forward_chunk_max(void);
/* Whether the expert stage of a chunked prefill groups the chunk's rows by expert
 * (me_moe_forward_multi) or runs the serial per-token pass (me_moe_forward) T times.
 * Grouping reads the *distinct* experts of the window instead of T*top_k of them, which
 * is a byte saving, but it sums a row's expert contributions in bucket order instead of
 * route order and, where the type has one, takes the shared-dequant kernel, which moves
 * the block scale onto the weight. Two reassociations of ~1e-6 relative, so the switch
 * exists before the measurement does and one load decides both. */
void me_forward_set_moe_grouped(me_forward *f, int on);
int me_forward_get_moe_grouped(const me_forward *f);
/* How many rows of a chunk one grouped expert pass covers, clamped to 0..ME_CHUNK_MAX
 * (above, where is the measured cost curve). 0 and any width at or above the chunk pass
 * the whole chunk in one call, which is what shipped before the curve was measured; a
 * smaller tile hands the expert stage several windows of the same chunk, so a bucket is
 * narrower and one walk of an expert's quantiser is less likely to be nearly empty.
 * Router, per-row top-k selection and the shared expert stay whole-chunk: this is a
 * width for the bucketed kernels only. A row lands in one window, and a window's buckets
 * are sorted by expert id exactly as a chunk's are, so a row's contributions are summed
 * in the same order whichever tile computes it. What a narrower window can change is
 * which rows share a walk of a bucket's rows, and where the type has several multi forms
 * that is a different order of the same products - the same ~1e-6 the grouping switch
 * itself moves. It only costs what it saves when a row still shares an expert with
 * another row of its window, so it is a lever on wide chunks and a no-op below it. */
void me_forward_set_moe_tile(me_forward *f, int rows);
int me_forward_get_moe_tile(const me_forward *f);
/* Whether a chunk's expert stage is one dispatch of a stage graph, with the shared
 * expert's projections running beside the grouped expert walk instead of after it
 * (ME_MOE_CO_DEFAULT, which is on, and `make forward` is what priced it). The
 * arithmetic of both halves is untouched: same kernels, same rows, same order of
 * sums per output, so the trunk the two produce is the same bytes. What differs is
 * which thread is where, which is why this is a switch and not a rewrite. */
void me_forward_set_moe_co(me_forward *f, int on);
int me_forward_get_moe_co(const me_forward *f);
/* Whether a window's rows are read out of the head together: one walk of the output
 * matrix with the rows blocked through it, rather than one walk of the same 497 MiB
 * per row (on, ME_HEAD_BATCH=0 to turn off). No arithmetic differs - each row comes
 * from the same kernel on the same inputs - so what this moves is only bytes read
 * twice, which is why `make forward` can A/B it on one load. */
void me_forward_set_head_batch(me_forward *f, int on);
int me_forward_get_head_batch(const me_forward *f);
/* Whether the sparse attention walks the selected cells once per KV group, serving
 * the twelve query heads that share it from one read of a key and value row (the
 * default), or once per query head. The two read the same rows, multiply the same
 * numbers and normalise the same way; what differs is the order the sums are formed
 * in and, for the first, how many times a cache line is walked. Worth about 1e-6
 * relative on the attention output, so one load can answer both which walk is faster
 * at a given context length and whether the loss moved. */
void me_forward_set_attn_fused(me_forward *f, int on);
int me_forward_get_attn_fused(const me_forward *f);
long me_forward_vocab(const me_forward *f);
int me_forward_ctx(const me_forward *f);
long me_forward_pos(const me_forward *f); /* tokens fed so far */
/* 1 when the key and value cache holds q8_0 rows, 0 when it holds f32. Reported
 * by every layer that prints what it is serving from, because it is a fact about
 * the answers rather than a detail of the layout. */
int me_forward_kv_q8(const me_forward *f);
/* Bytes of sequence state this forward owns, and the bytes each further token of
 * context costs. Either may be NULL. Concurrency is capped by these two and not by
 * bandwidth, and the cache's width is most of the second one: 12 KiB per token at
 * the q8_0 default against 48 with f32 keys and values. */
void me_forward_state_bytes(const me_forward *f, size_t *total, size_t *per_token);
/* ---------------------------------------------------------------- rewind points
 *
 * A sequence is two shapes of state, and the difference decides what putting one
 * back costs. Everything that grows with the sequence - keys, values, the
 * indexer's raw and pooled keys, the token ids - is append-only: the position says
 * how much of it is live, and the next token overwrites the rest. So a rewind
 * copies only what is a recurrence in place, which is three buffers: the delta-net
 * matrices and the two short convolution rings, plus the position those rings are
 * indexed by (each ring's head is `pos % rows`, so the position is what makes the
 * copy exact rather than approximately right).
 *
 * That is 118 MB for this checkpoint whatever the prompt is, against the 650 MB a
 * copy of the cache range would cost at 11,000 tokens - and the important half is
 * that it does not grow with the prompt at all. The cost is three copies, about
 * 3 ms at the memory ceiling, plus 4 bytes per token covered.
 *
 * What is deliberately not in one, and why that is safe:
 *   - the PLE row cache, keyed by row id rather than by position, so a stale entry
 *     is a miss and never another sequence's row; the prefetch queue *is* positional
 *     and is therefore emptied by a restore;
 *   - the MoE expert histogram, which counts rather than computes;
 *   - the diagnostics, which describe what this forward has run and not where the
 *     sequence stands;
 *   - the chunk cursors, which every chunk sets before it reads them.
 *
 * Take a snapshot between calls, never between two tokens of one chunk, because a
 * chunk is where the state is mid-update. A prompt that has just been ingested is
 * the natural place: me_forward_prefill ends on a chunk boundary. */
typedef struct me_state me_state;

/* Bytes one rewind point of this forward costs, and therefore how many a memory
 * budget buys. Includes the ids it covers, which is what lets a caller match a
 * prompt against it without going near the sequence. */
size_t me_state_size(const me_forward *f);
me_state *me_state_new(const me_forward *f); /* NULL when out of memory */
void me_state_free(me_state *s);
/* Records the state as it stands, position included. 0, or -1 if `out` came from a
 * forward of a different shape, in which case nothing was written. */
int me_forward_snapshot(const me_forward *f, me_state *out);
/* Puts it back - the three recurrences, the position, the ids, an empty prefetch
 * queue - and returns 0, or -1 without touching `f` at all. The snapshot stays
 * valid and can be restored repeatedly. */
int me_forward_restore(me_forward *f, const me_state *in);
/* Cells [from, to) of a single-sequence pass - keys, values, the indexer's keys, ids and
 * rope positions - out of the caches and back. A rewind point holds the recurrences only
 * and relies on the cells under it staying put; these are what lets a caller keep the
 * cells another prompt is about to overwrite and give them back to their conversation.
 * bytes() is 0 for a range or a pass these cannot serve. */
size_t me_forward_cells_bytes(me_forward *f, long from, long to);
int me_forward_cells_get(me_forward *f, long from, long to, void *buf);
int me_forward_cells_put(me_forward *f, long from, long to, const void *buf);
/* How many tokens a rewind point covers, and the ids of those tokens. Both belong
 * to the snapshot and are good until it is freed. */
long me_state_pos(const me_state *s);
const uint32_t *me_state_ids(const me_state *s);
/* The ids a state answers to, overwritten with the caller's own spelling of the same
 * prefix: the pass keeps the image token at an image position, and a caller that tells
 * two images apart keeps something that does. n has to be the state's position. */
int me_state_set_ids(me_state *s, const int *ids, long n);
/* The vector the output projection reads: the head mixer's output for the token
 * the last step fed. Two implementations of one graph disagree about 248320
 * logits and about nothing else, so comparing this is comparing the whole trunk;
 * and because the projection is a single matrix, a difference here is neither a
 * rounding argument nor a vocabulary argument. Returns the number of floats
 * written, or -1 if dst is too small or probes have overwritten it. */
long me_forward_hidden(const me_forward *f, float *dst, long n);
void me_forward_diag_of(const me_forward *f, me_forward_diag *out);

/* ------------------------------------------------------- a rewindable window
 *
 * Speculation feeds a target pass a row per draft token plus the token they all
 * follow, and keeps only the rows that agreed. Everything the target computed
 * past the first disagreement therefore has to be un-done, and most of a
 * sequence's state cannot be: the gated-delta-net state is a dense recurrence with
 * no position in its address, so the state after row 5 is not recoverable from the
 * state after row 8.
 *
 * The rest is positional and so self-correcting - the attention cache and the
 * indexer's raw and pooled keys are written at an address derived from the
 * position, which means re-feeding a position overwrites exactly what the abandoned
 * row left there. The two conv histories are the shape that argument does not
 * cover, and they are copied with the state: a *minimal* ring holds `kernel-1`
 * rows for the whole sequence, so a tap of position `pos` is not the row addressed
 * by `pos` but whatever those slots hold, and an abandoned row at `p > pos` has
 * left its `qkv` in one of them to be read as the retained row's own history.
 *
 * A window's checkpoint is therefore one copy of the delta-net state and of both
 * conv histories per row, taken while that row's layer is still walking - which is
 * the only reason the rows of a checkpointed window run one at a time through the
 * block core instead of one dispatch per layer. One copy is 112 MiB of the 118 MiB
 * state; call it 3 ms at the memory ceiling, and it is spent inside the pass that
 * was already reading those bytes.
 *
 * As with a rewind point, the rows of a window are walked with the block core
 * once per row, so a checkpointed window is for the few rows of a draft and not
 * for a prompt: prefill keeps the chunked core and never takes one. */
typedef struct me_ckpt me_ckpt;

/* Room for the state after each of `rows` - 1 rows: the last row leaves the
 * sequence where it stands, so its copy would never be read. NULL when out of
 * memory, which for 8 rows is 788 MiB of the 118 MiB state. */
me_ckpt *me_ckpt_new(const me_forward *f, int rows);
void me_ckpt_free(me_ckpt *c);
/* One target pass over `T` rows starting at the position the sequence stands at,
 * with the state after every row but the last kept in `c` (whose `rows` has to be
 * at least `T`). No logits: they are per row, and see the next call. `T` of one is
 * legal and is what a window with nothing drafted is. */
int me_forward_step_window(me_forward *f, const int *tokens, int T, me_ckpt *c);
/* The logits a row of the window that just ran would have produced: that row's
 * head mixer and one walk of the output matrix. Called in row order, once per row,
 * and stopped at the first row whose token was not the one drafted.
 *
 * Stopping early still saves the trunk's work, which is the part a row past a
 * disagreement has no claim on, but it does not save the head: a window of more than
 * one row pays for all of its readable rows the first time one is asked for, in one
 * blocked walk of the output matrix rather than one walk per row. The row a draft
 * abandoned then costs a copy of the vocabulary, and the abandoned rows are what a
 * drafter that reads its own prompt is built to keep few. */
int me_forward_row_logits(me_forward *f, int row, float *logits_out);
/* All `rows` rows at once, `rows` * vocab floats out, from row 0 of the window in
 * flight. Same numbers as reading them one at a time - each row comes from the same
 * kernel on the same inputs - for one walk of the output matrix instead of `rows`
 * of them, which is the difference between 497 MiB and `rows` times it. Returns -2
 * if any row came out non-finite. */
int me_forward_window_logits(me_forward *f, int rows, float *logits_out);
/* Back to the state after row `boundary` of the window that `c` holds, with the
 * sequence's length set to match. `boundary` is one of `1 .. rows - 1`: the last
 * row is where the window already left the sequence, and the state before its first
 * row is the one thing a window cannot put back. Everything that is not addressed
 * by position is copied back - the delta net and both conv histories - and the
 * rows past it in the caches are left as they are, because every one of them is
 * overwritten before it is read again, which is the whole argument for that part
 * being a position and not a restore. The rows up to and including the boundary
 * stay readable with me_forward_row_logits, because a rewind moves the state and
 * not the trunk's activations, and the row a window ended on is the one the
 * caller still wants the head's answer for. Returns the position it left, or -1. */
long me_forward_rewind(me_forward *f, me_ckpt *c, int boundary);
/* The same boundary, as a rewind point: the three recurrences, the position, and
 * the ids up to it, into `out` (which must have been made for this forward, and is
 * completely overwritten). What the window itself cannot put back - a state for
 * later, rather than one to go back to - is what this is for: see
 * me_forward_step_window for why the row a window starts on is a position some
 * later request will want returned. Returns 0, or -1 with `out` untouched. */
int me_ckpt_state(const me_forward *f, const me_ckpt *c, int boundary, me_state *out);

/* ------------------------------------------------------------- draft head
 *
 * The nextn block of a head opened through me_forward_opts::mtp_model. It is one
 * more decoder block - full attention with the indexer, routed and shared experts -
 * with a fold in front of it and a mixer behind it, and it is the block these
 * checkpoints were trained to draft with.
 *
 * What it reads, per row, is a pair: the embedding of the token at position p and
 * the four-stream residual of the position *before* it. That is the fold as the
 * head was trained (ref/qwen4exp.cpp:629-636 normalises both halves and projects
 * their concatenation), and it is what makes a chain of draft rows close: a row's
 * exported residual is the h for the token that row predicted, so row 0 seeds from
 * the trunk and every row after it seeds from the row before.
 *
 * The head's own keys and values live in one more slot of the same caches, at the
 * positions of the tokens fed to it, so a chain leaves the head able to attend over
 * the sequence it drafted. Nothing here moves the trunk's position or touches its
 * state: a draft row is a query, and the sequence stays where the target left it. */

/* 1 when a head is open and me_forward_mtp_row can be called. */
int me_forward_has_mtp(const me_forward *f);

/* The width of the residual a draft row reads and writes: HC streams of the model
 * width, which is what a caller sizes `h_in` and `h_out` with. */
int me_forward_hc_dim(const me_forward *f);

/* The hyper-connection residual of one row of the chunk that just ran: the
 * hc_dim-wide four-stream residual before the output mixer, which is exactly the
 * half of a draft row's input that comes from the target. `row` is a row of the
 * pass in flight (me_forward_row_logits takes its rows the same way), or -1 for the
 * last of them - the last token the pass consumed, which is the row a draft of the
 * next token seeds from. The return is hc_dim, or -1 when there is no such row. */
long me_forward_row_hidden_hc(const me_forward *f, int row, float *dst);

/* `T` draft rows: tokens `toks` at positions `pos0`..., each with the residual in
 * row t of `h_in` (rows `me_forward_row_hidden_hc` wide apart). The exported
 * residual of row t goes to row t of `h_out` (may be NULL), and when `logits` is
 * not NULL the head runs for every row, T rows of the vocabulary.
 *
 * `h_out` may not alias `h_in` unless they are the same pointer; `h_in` may be the
 * trunk's own residual, which is why the rows are read before anything is written.
 * 0 on success, negative when there is no head, the row does not fit, or the walk
 * produced a non-finite value. */
int me_forward_mtp_rows(me_forward *f, const int *toks, const float *h_in, int T, long pos0,
                        float *h_out, float *logits);

/* One draft row, which is the call a drafter actually makes: T of 1. */
int me_forward_mtp_row(me_forward *f, int token, long pos, const float *h_in, float *h_out,
                       float *logits);

/* The target's four-stream residual at the position of a token this pass consumed,
 * which is the half of a draft row's input that comes from the target. A pass keeps
 * the rows it walked and the one row before them, so every position a drafter can be
 * standing at is answerable and older ones are not: -1 when this pass has no such
 * row, rather than the nearest one it does. The return is hc_dim.
 *
 * `p` is a position, not a row: which position pairs with the token a draft row is
 * fed is `me_forward_get_mtp_back`'s answer, and a caller chains a draft by feeding
 * row i the residual row i-1 exported. */
long me_forward_mtp_hidden(const me_forward *f, long p, float *dst);

/* Feed the head the prompt it was not part of: rows for cells 1..n-1 of the
 * sequence already fed, taken from the residuals the prefill left behind. A prompt
 * of n tokens leaves the head able to attend over n-1 of its cells, and it is what
 * a draft row's attention was trained to expect. On by default when a head is open;
 * 0 turns it off to measure what it is worth (it is one more block walked per
 * prompt token, and the prompt is the one place a chunk makes that cheap). */
void me_forward_set_mtp_warm(me_forward *f, int on);
int me_forward_get_mtp_warm(const me_forward *f);

/* How far the residual a draft row reads lags the token it is fed: 1 (the default,
 * and what the head files' nextn block trains on) pairs the embedding of a position
 * with the residual of the one before it, 0 pairs it with its own. It is a knob and
 * not a constant because the only instrument that can tell the two apart is an
 * accept rate, and both are one load: flipping it re-warms nothing, so compare it on
 * two runs of one prompt from a reset pass, which is what `make forward` does. */
void me_forward_set_mtp_back(me_forward *f, int back);
int me_forward_get_mtp_back(const me_forward *f);

/* Depth probes: the logits the head would have produced at a given depth.
 *
 * After each listed layer the head mixer and the output projection run on the
 * residual as it stands, and those logits go to buf + i*vocab (the caller
 * allocates n * vocab floats). Teacher-forced loss against the same continuation
 * then says which layer class stopped helping, which is the difference between
 * "the model is wrong" and "layer 1's PLE is wrong" - and without it every
 * hypothesis costs one load per guess. Costs one lm_head per probe per step;
 * probes are off unless this is called, and off again with n = 0. */
void me_forward_probe_set(me_forward *f, const int *layers, int n, float *buf);

/* Swap the hypothesis and the instrumentation of an open pass without opening a
 * second one, which matters because each holds a sequence's worth of state
 * caches. Call reset() afterwards: state a different variant produced is not
 * comparable. */
/* The variant bits this pass runs with (what a reconfigure has to hand back). */
unsigned me_forward_variant(const me_forward *f);
void me_forward_reconfigure(me_forward *f, unsigned variant, int profile);

/* ------------------------------------------------------------------ sampler
 *
 * Temperature, top-k, min-p and top-p over a logits vector, with the defaults the
 * checkpoint ships (top_k 20, top_p 0.95, temp 1.0 in general.sampling.*).
 * Greedy when temp is 0, which is what a determinism check wants. */

typedef struct {
    float temp;   /* <= 0 = greedy */
    int top_k;    /* <= 0 = off */
    float top_p;  /* >= 1 = off */
    /* Drop anything whose probability is below this fraction of the best token's.
     * The one filter that scales with how confident the model is, which is why a
     * flat 0.0 is the interesting value: it changes nothing when the distribution
     * is peaked and cuts hard when it is flat. 0 = off. Applied after top-k and
     * before the nucleus, so it can never remove the argmax. */
    float min_p;
    unsigned seed;
} me_sampler_opts;

/* Filled with the file's own sampler.* keys where it has them and the
 * documented defaults otherwise. */
void me_sampler_opts_from_model(me_model *m, me_sampler_opts *o);

/* One call per logits vector: sorts what it has to, draws, returns the id.
 * Returns -1 when every logit is -inf or the vocabulary is empty. */
int me_sample(const float *logits, long n, const me_sampler_opts *o, uint64_t *rng);
/* The filtered distribution me_sample draws from: (id, probability) pairs, at most n,
 * summing to 1. Returns how many, or -1. Not thread-safe (shared scratch). */
long me_sample_dist(const float *logits, long n, const me_sampler_opts *o, int *ids, float *p);

/* ------------------------------------------------------------------ vision
 *
 * The mmproj's vision tower (src/vision.c): image bytes in, one row of the trunk's
 * width per merged 2x2 group of 16-pixel patches out, in raster order of the merged
 * grid. Everything from decoding to the patch grid reproduces llama.cpp's qwen3vl
 * path, so an image is sized and sampled the way the model saw images; the tower
 * itself is f32 over the file's BF16 weights. Opened at engine open, out of bytes
 * that are already resident; run only for a request that carries an image. */

typedef struct me_vision me_vision;

typedef struct {
    double preprocess, patch, blocks, merge; /* seconds */
    double attention;                        /* the part of `blocks` that is attention */
    long patches;
    int width, height; /* the size the image was resampled to */
} me_vision_stats;

/* max_tokens caps the merged tokens of one image (llama.cpp's default is 4096); the
 * size an image is resampled to is chosen to stay inside it. */
me_vision *me_vision_open(me_model *mmproj, int max_tokens, char *err, size_t errn);
void me_vision_close(me_vision *v);
int me_vision_dim(const me_vision *v);
int me_vision_max_tokens(const me_vision *v);
/* PNG, JPEG, GIF and BMP through stb_image, WebP through libwebp when the host has
 * it. *rgb is malloc'd, w*h*3 bytes. */
int me_vision_decode(const void *bytes, size_t n, unsigned char **rgb, int *w, int *h, char *err,
                     size_t errn);
/* The merged grid an image of w x h encodes to: nx * ny rows of output. */
int me_vision_grid(const me_vision *v, int w, int h, int *nx, int *ny);
/* Returns the rows written (nx * ny), or -1. `progress` is asked after every block and
 * a non-zero answer abandons the encode. */
long me_vision_encode(me_vision *v, const unsigned char *rgb, int w, int h, float *out,
                      long cap_rows, int *nx, int *ny, int (*progress)(void *, long, long),
                      void *progress_user, me_vision_stats *st);

/* ------------------------------------------------------------- engine hook
 *
 * The smallest thing a generator has to be for the HTTP layer to use it. It
 * exists so the serving path can be finished, tested, and curl-driven while
 * the forward pass is still missing, and so "the model" is one pointer swap
 * rather than a refactor of six files.
 *
 * Generation is push-based on purpose: the caller cannot batch, but it can
 * cancel, which is the only way a disconnected SSE client stops a 12 GB/s
 * decode from running to completion for nobody.
 */

typedef struct {
    const char *mime; /* "image/png", "image/jpeg", ... or NULL if unknown */
    const void *bytes;
    size_t len;
} me_image;

typedef struct {
    const char *text; /* rendered prompt, UTF-8, NUL-terminated */
    const me_image *images;
    int n_images;
    int is_chat; /* 1 = chat transcript, 0 = raw completion prompt */
} me_prompt;

typedef struct {
    int max_tokens;
    float temp;  /* 0 = greedy, negative = the engine's default */
    /* 0 in each of these three means "what the checkpoint says", which is how a
     * client that sends nothing gets the model's own sampling. Beyond that a
     * request can be explicit about turning a filter off, which is what the
     * negatives are for: top_k < 0 and min_p < 0 mean off, top_p 1 means off.
     * The HTTP layer is what tells "absent" from "sent as 0", and maps a sent 0
     * to the negative, so a client can always ask for the whole distribution. */
    int top_k;
    float top_p;
    float min_p;
    /* OpenAI's two penalties over the answer so far: every token that has appeared in
     * it has its logit lowered by presence_penalty, and by frequency_penalty once more
     * for each time it appeared. 0 is off; negative encourages repetition. Either one
     * set turns speculation off for the request, because a draft is checked against
     * the unpenalised distribution. */
    float presence_penalty, frequency_penalty;
    unsigned seed;
    int spec_k;  /* draft length; 0 disables speculation */
    int eos;     /* vocabulary id that ends generation, or -1 */
    /* Ingestion progress for this request and nobody else's: called on the thread
     * that is feeding the prompt, once a chunk has landed. It belongs to the request
     * because a server that batches has several prompts in one engine at once, and
     * one hook per engine cannot say which of them is making progress. On a batched
     * lane it fires from the driver thread while that driver is feeding this
     * request's slices, which is the only honest place it could fire from. */
    me_progress_cb progress;
    void *progress_user;
} me_gen_opts;

typedef struct {
    long tokens;
    double seconds;
    long steps, drafted, accepted; /* verbatim from me_spec_stats */
    double tok_per_step;
    int truncated; /* hit max_tokens rather than eos */
    /* The token ceiling the reply actually ran under: what was asked for, or
     * what the context left after the prompt, whichever was smaller. A caller
     * that asked for 64000 needs this to tell a finished answer from one the
     * window ended, which is the same question `truncated` answers when the
     * client set its own limit. */
    long budget;
    /* Tokens of the prompt that did not have to be put through the network
     * because the sequence already ended where this prompt begins. A client that
     * charges for what was computed needs this number, and so does anyone
     * wondering why a second turn was quick. */
    long cached;
    /* Tokens at the beginning of the prompt that had to be thrown away because the
     * prompt plus the answer did not fit the window. The sequence is fixed, so what
     * leaves is the front of the transcript - the system prompt, the earliest tool
     * result - and a reply that ignored them looks like a model that cannot
     * follow instructions rather than like a window that ran out. A caller that
     * could have sent less needs to see this number rather than infer it. */
    long dropped;
    /* How the reuse above was obtained, since the two cost differently: 1 means the
     * sequence was put back onto a rewind point kept from an earlier request, 0
     * that it was still standing where this prompt begins. A turn that reuses by
     * extension has not gone anywhere; one that reuses by rewind copied state back
     * and then read only what the new turn added. */
    int rewound;
    /* How far this prompt agreed with the rewind points on hand, in tokens, whether
     * or not any of them was usable: the longest agreement between this prompt and
     * any stored boundary, full or partial. It is what turns "the cache did not
     * help" into a sentence with a position in it. A prompt that rewrote something
     * in its own history reports the token where the rewrite starts, which is the
     * thing to fix; one that reports its whole length matched a boundary and yet
     * reused nothing has a different problem. */
    long rewind_lcp;
    /* Microseconds spent taking and restoring rewind points for this request. It is
     * the cost side of `cached`: a 118 MB copy is a few milliseconds, and a number
     * that says so is what makes the saving checkable rather than asserted. 0 when
     * no copy happened. */
    long snapshot_us;
    /* Seconds from the request starting to its prompt being read (the part of `seconds`
     * that was ingestion), so a rate can be quoted for each half: an answer's tok/s over
     * the whole wall is a number dragged down by however long its prompt was. 0 where
     * the path does not separate them. */
    double prefill_seconds;
    /* The prompt as the pass reads it: tokens plus the rows the images became. A text
     * prompt has as many as its tokens; an image adds its merged grid. 0 where the
     * path does not count them. */
    long prompt_rows;
    /* Images seen, how many of them had to be encoded this request (the rest were
     * inside the part of the prompt that was reused), the rows they became, and the
     * seconds the tower took. */
    int images, images_encoded;
    long image_rows;
    double vision_seconds;
    /* Why a request was refused, when the reason is the request's and not the engine's
     * (an image that does not decode, say). Empty otherwise. */
    char error[192];
} me_gen_stats;

/* Emits generated text in order; `utf8` is a fragment and need not be a whole
 * token. Non-zero stops generation. */
typedef int (*me_text_cb)(void *user, const char *utf8, int nbytes);

/* ---- the same stream, with the structure left in ----
 *
 * A reply from this model is not only text. Its reasoning block, the end of its
 * turn, and a request to call a tool are control tokens, and a client that is
 * told "here are three characters" cannot tell any of that apart from prose.
 * The text callback above drops them, which is exactly right for a completion
 * endpoint and useless for a chat one, so this reports every token the decoder
 * emits, with two rules:
 *
 *   - a control token arrives with nbytes 0 and no text, because its bytes are
 *     structure and structure is not something to render
 *   - the end-of-sequence token is reported before generation stops, so a
 *     listener can see a turn close rather than infer it from silence
 */
typedef struct {
    int id;
    int special;    /* 1 = a control token of the checkpoint's vocabulary */
    const char *utf8; /* "" when there is nothing to render */
    int nbytes;
} me_token_out;

typedef int (*me_token_cb)(void *user, const me_token_out *t);

typedef struct {
    char id[128];
    char arch[64];
    char quant[160];    /* byte-weighted mix, e.g. "87.2 GiB: IQ4_NL 52%, ..." */
    char label[64];     /* general.name, e.g. "Qwen4-35B-A3B" */
    char size_label[32];/* general.size_label, e.g. "512x56B" */
    /* why can_generate is 0, in words for the client. Roomy on purpose: the
     * sentence names every missing component and every implemented one, and a
     * snprintf that truncates it mid-word turns an honest refusal into something
     * that reads like a bug (it happened at 1024). */
    char why[1536];
    int is_checkpoint;  /* 1 = real GGUF metadata was read from disk */
    int can_generate;
    int n_volumes;
    long long n_tensors;
    long long bytes;
    int n_threads;
    int spec_k;
    /* Architecture facts as the checkpoint states them; 0 when it does not
     * say. These are what the forward pass would be written against. */
    int n_blocks;
    int n_embd;
    int n_experts;
    int n_experts_active;
    int n_ctx_train;
    /* Sequence capacity this engine will actually take: the cache, indexer keys
     * and recurrent state allocated at launch. A client planning a conversation
     * needs the window the server has, which is not necessarily the one the file
     * was trained for. 0 = none was allocated. */
    int n_ctx;
    int n_vocab;
    int eos_token_id;
    int image_token_id;
    /* The vision tower is open (an mmproj was given and it is a tower this build
     * encodes), and the merged tokens one image may become. 0 = images are described
     * in the prompt text instead of shown. */
    int has_vision;
    int image_max_tokens;
    int has_chat_template; /* tokenizer.chat_template present in the file */
    int has_mtp_head;      /* any tensor that could drive me_spec_opts.spec_k */
    /* The draft head, when it is a file rather than a tensor in the checkpoint.
     * Reported with its path because a server that speculated from a head nobody
     * can point at is indistinguishable, from outside, from one that guessed. */
    char mtp_path[512];
    char mtp_stage[32];    /* where its bytes are, in the same words as `stage` */
    char mtp_quant[96];    /* byte-weighted mix of its own tensor types */
    long long mtp_tensors;
    long long mtp_bytes;   /* weight bytes the file holds */
    int mtp_layers;        /* <arch>.nextn_predict_layers, 0 when it does not say */
    int mtp_head_blocks;   /* decoder blocks it carries beyond the checkpoint's */
    /* 1 when the pass really opened that head and greedy requests draft from it,
     * 0 when it is resident bytes only and the n-gram drafter answers instead. A
     * head that was staged and never walked is a GiB of RAM an operator is paying
     * for without knowing, so the two states cannot share a field. */
    int mtp_drafting;
    int has_tokenizer;     /* real BPE tokenizer loaded; counts are exact */
    char tokenizer[224];   /* what was loaded, or why it could not be */
    /* Where the weight bytes live. On this host the difference between "mmap"
     * and "ram" is four orders of magnitude per expert read, so every response
     * says which one it is serving from. */
    char stage[32];
    long long stage_bytes;
    long long stage_cached;
    int stage_pinned; /* 0 = reclaimable, 1 = mlock, 2 = hugetlb (never pageable) */
    /* How the key and value cache holds its bytes, since that decides what the
     * answers are worth: "q8_0" is one byte per value with a scale per head, and
     * an accurate model of a quantized cache is a slightly different model. */
    char kv_cache[16];
    /* What the turn cache was given to hold rewind points, and what one point
     * costs. Reported rather than assumed by the reader, because the default sizes
     * itself against the memory still free once the weights are resident. Both are
     * 0 when there is no cache. */
    int turn_cache_mib;
    long turn_slot_bytes;
    /* Whether that budget was inferred at open or handed in, how many points the
     * inferred budget asks for, and - when there is no cache but there is a forward
     * pass to have one for - why not. "off" and "the host cannot afford a point"
     * are different facts and a client cannot tell them apart from a zero. All are
     * 0 or empty when the engine holds no sequence. */
    int turn_cache_auto;
    int turn_cache_points;
    char turn_cache_err[112];
    /* Sequences this engine drives through one weight walk, and what one of them
     * gets: `n_ctx` above is already the per-sequence window when this is above 1,
     * because the caches are shared and not copied. 1 means the serial engine. */
    int n_batch;
} me_engine_info;

typedef struct me_engine me_engine;

/* What a caller with no opinion about draft length asks for. The measured answer
 * depends on which drafter the engine ended up with, and docs/DESIGN.md 4 is the
 * measurement: one drafted token is what a resident nextn head is worth drafting, two
 * is what the n-gram hash is worth, and every longer draft costs the target more to
 * verify than the tokens it saves. 0 means off, and always did. */
#define ME_SPEC_K_AUTO (-1)
#define ME_SPEC_K_HEAD 3
#define ME_SPEC_K_NGRAM 2

typedef struct {
    const char *model_path; /* GGUF volume 0, or NULL for the selftest engine */
    const char *mmproj_path;
    /* Merged tokens one image may encode to; the image is resampled to stay inside
     * it. 0 = llama.cpp's default for this tower, 4096. */
    int image_max_tokens;
    /* A draft head delivered as a separate GGUF (one nextn block plus the norms
     * around it). Placed in memory at launch exactly like the checkpoint, and
     * refused at launch if it is a head for another model. */
    const char *mtp_path;
    const char *id;   /* model id reported to clients */
    int n_threads;    /* 0 = all cores */
    /* Fewer threads than the pass for a lone token's weight walk, in
     * me_forward_opts.walk_threads; 0 = the default, which is the pass width,
     * because a step measured as a step is fastest with every thread the pass has
     * even though one kernel's walk of the same bytes is not (ideas.md 7.26).
     * `--walk-threads N`, ME_WALK_THREADS. */
    int walk_threads;
    int spec_k;       /* default draft length, or ME_SPEC_K_AUTO for the drafter's */
    float temp;       /* default temperature; negative = the checkpoint's own */
    /* Defaults the server offers when a request does not say, in the same "0 means
     * the checkpoint's own value" convention as me_gen_opts. This is what makes
     * `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` mean the same thing here as
     * it does on the other server on this host. */
    int top_k;
    float top_p, min_p;
    int n_ctx;      /* sequence capacity a request may use: the KV cache, the
                     * indexer keys and the recurrent state are all sized by it.
                     * 0 = 4096. */
    int kv_f32;     /* nonzero: full-precision key and value cache instead of q8_0 */
    int attn_head_walk; /* nonzero: per-query-head attention walk instead of the
                         * one pass per KV group the engine runs by default */
    /* ME_STAGE_MMAP / _RAM / _HUGE (+ME_STAGE_STRICT, +ME_STAGE_DESCRIBE for a
     * metadata-only open). Only meaningful with a model_path; the selftest
     * engine has no bytes to place. */
    unsigned stage;
    /* What the turn cache may hold, in MiB. A rewind point is the recurrent state
     * of a sequence (118 MB for this checkpoint) plus 4 bytes per token it covers,
     * and it does not grow with the prompt, so the number of them a budget buys is
     * the number of turn boundaries the server can go back to. 0 lets the engine
     * decide at open, from the memory still free once the weights are resident, and
     * `me_engine_info.turn_cache_mib` reports what it chose; negative turns the
     * cache off, which is the way to measure what it is worth. */
    int turn_cache_mib;
    /* The projection walk: the smallest tensor, in MiB, over which a chunked pass may
     * spread its tokens by blocking them through one sweep of the weights instead of
     * sweeping the tensor once per token. 0 takes the default this build ships with,
     * negative never blocks (the ordered walk, one sweep per token), and a positive
     * number is that many MiB. Overrides ME_PROJ_MB, which the forward pass reads at
     * open; docs/DESIGN.md §12 holds the measurement that decided the default. */
    int proj_chunk_mb;
    /* Sequences driven through one walk of the weights at once. 0 and 1 are the
     * serial engine every caller before this field had: one request holds the
     * engine, the next one waits for the lock, and a lone decode step reads the
     * 5568 MiB a token costs with the machine to itself.
     *
     * Above one, requests share the weight read: B decode rows go through the
     * trunk in one sweep, which `make batch` measures at 2.22x of one row at B=8
     * for 0.060 nats a token of logit (ideas.md 7.25) - the only multiplier left
     * on a host where a single row already reads those bytes at 97 % of the
     * measured ceiling. That price is what a multi-row chunk does to a Q8_0
     * projection and a bucketed expert walk, and it is charged only to a step that
     * actually has more than one row, so a lone request on a batched engine still
     * gets the bits it gets today.
     *
     * What it costs besides the nats, all of it reported at startup: the caches do
     * not grow with B, so a sequence gets n_ctx/B tokens of window; the recurrent
     * state is replicated, so B sequences cost (B-1) times 216 MiB; and a batched
     * lane runs neither speculation nor the turn cache, because both are one
     * sequence's state and the pass cannot rewind eight of them independently.
     * Refused together with a draft head, which the lane has no way to run. */
    int n_batch;
} me_engine_opts;

/* Opens the engine. `stage` says where the checkpoint's bytes live; the default
 * ME_STAGE_AUTO reads the whole checkpoint in at open and pins it, on STRICT
 * terms: an engine that cannot get every weight byte into memory fails here
 * instead of listening from behind a disk. err is filled on failure (and on a
 * warning worth printing, such as a hugetlb pool that was too short). */
me_engine *me_engine_open(const me_engine_opts *o, char *err, size_t errn);
void me_engine_close(me_engine *e);
void me_engine_describe(const me_engine *e, me_engine_info *out);
/* Reuse of the sequence the forward pass is holding: a request whose prompt is
 * that sequence plus new tokens feeds only what was added. On unless turned off,
 * and returns what it was. Turning it off discards what was being held. */
int me_engine_prefix_cache(me_engine *e, int on);
/* The kept cells (src/engine.c, spans_save): how many ranges, their bytes, the budget,
 * and how often a range was kept and how often one was put back under a point. */
void me_engine_span_stats(me_engine *e, long *spans, long long *bytes, long long *budget,
                          long *saves, long *puts);
/* The checkpoint's tokenizer, or NULL when the file's tokenizer could not be
 * loaded (or this is the selftest engine, which has no vocabulary). Owned by
 * the engine; callers must not close it. Reported token counts use it when it
 * is present so usage.prompt_tokens is exact rather than estimated. */
me_tok *me_engine_tok(me_engine *e);
/* Serialised: one decode at a time, because it is bandwidth-bound and the MoE
 * scratch is shared. Returns tokens emitted, or -1. */
long me_engine_generate(me_engine *e, const me_prompt *p, const me_gen_opts *o, me_text_cb cb,
                        void *user, me_gen_stats *st);
/* The same generation, reported token by token with its control tokens intact.
 * Returns tokens emitted, or -1. */
long me_engine_generate_tokens(me_engine *e, const me_prompt *p, const me_gen_opts *o,
                               me_token_cb cb, void *user, me_gen_stats *st);

/* How many sequences the batched lane is driving right now, between 0 and the
 * engine's `n_batch`. What /status shows next to the width it was opened with, since
 * "batched" and "eight requests in the walk at once" are different claims and only
 * the second one says the engine is doing what it was configured to do. */
int me_engine_batch_active(me_engine *e);
/* What the turn cache is doing, for anything that has to explain a fast second
 * turn without being able to see the terminal: how many rewind points the budget
 * buys, how many exist, what they cost in bytes, and how many prompt tokens this
 * engine has not had to read a second time. Any may be NULL; an engine with no
 * sequence to go back to - the selftest engine - reports zero slots. */
void me_engine_turn_stats(me_engine *e, long *slots, long *held, long long *bytes,
                          long long *cached_tokens);
/* The projection walk in force, in bytes: a tensor at or above this is blocked
 * through one sweep for a whole chunk rather than swept once per token, and 0 means
 * nothing is ever blocked. Reports what the forward pass is doing rather than what
 * was asked for, because the option and ME_PROJ_MB can disagree; an engine with no
 * forward pass reports 0. */
size_t me_engine_proj_chunk(me_engine *e);

/* ------------------------------------------------------------------ serving
 *
 * OpenAI-compatible endpoints: GET /v1/models, GET /health,
 * POST /v1/chat/completions, POST /v1/completions, with stream: true as SSE.
 */

/* Whether me_serve should draw its live panel. See me_serve_opts.ui. */
typedef enum {
    ME_UI_AUTO = 0, /* stdout is a terminal */
    ME_UI_ON = 1,
    ME_UI_OFF = -1
} me_ui_mode;

typedef struct {
    int port;
    /* --host: the address or name to listen on ("127.0.0.1", "::1", "[::1]",
     * "localhost", "192.168.1.5"); NULL = every interface, IPv4 and IPv6 */
    const char *bind_addr;
    int max_conns;
    int verbose;
    /* Milliseconds a streamed reply may go without a byte before an SSE comment is
     * written, so that a reader which went away during a minutes-long ingestion is
     * noticed then rather than after the whole turn was generated for nobody: an
     * 11,758-token prompt holds the engine 862 s before a delta exists, and nothing
     * else on the wire says anything during that time. This is not a way to satisfy
     * a client's stream idle deadline - a client that credits a deadline per parsed
     * part credits nothing here, because a comment parses to no part; see the note
     * at sink_progress. 0 means the default (15 s); negative turns the comments off. */
    int sse_keepalive_ms;
    /* Replay an assistant turn that carried no reasoning text as an empty reasoning
     * block, which is the spelling the chat template uses. Off by default: an empty
     * block is not a neutral placeholder but the shape this model reads as "this
     * assistant thought of nothing", and a client that keeps thinking for itself and
     * never sends it back (crush does) would then replay a transcript in which the
     * assistant never thinks. On puts the template-faithful empty block back, which
     * is what to compare against when measuring whether thinking got shorter. */
    int empty_thinking_blocks;
    /* --fast: a decode step reads IQ4_NL copies of the dense, expert and head matrices
     * (ME_I4_DENSE=nohc ME_I4_HEAD=1 ME_I4_MOE=1, set before the engine opens unless the
     * environment already names them). 29 tok/s against 20, +0.053 nats of perplexity,
     * +18.6 GiB; the panel says so. ideas.md Q4, Q10. */
    int fast;
    /* How long a SIGTERM waits for a request that is still running. The listener
     * closes immediately either way; this is the wait for the generation already
     * holding the engine, which `stopping` cuts short at the next pass, so the
     * number here is mostly a patience allowance for a keep-alive client sitting
     * between two requests. When it runs out the process exits without freeing the
     * engine, because freeing it under a thread that is still generating is not a
     * thing a shutdown path should do, and weights are the kernel's to reclaim
     * anyway. 0 means the default (5 s). */
    int shutdown_grace_secs;
    /* The live panel: tokens going through the network and tokens coming out,
     * redrawn several times a second on stdout. ME_UI_AUTO (the zero value) shows it
     * only when stdout is a terminal, which is also when the per-request log line
     * moves inside the panel rather than going to stderr beside it: two writers on
     * one screen make a scramble and not a log. */
    me_ui_mode ui;
    me_engine_opts engine;
} me_serve_opts;

void me_serve_opts_default(me_serve_opts *o);
/* Blocks until the listener fails. A request still running when the listener
 * closed gets shutdown_grace_secs to finish; one that outlives that exits the
 * process from inside this function, because the engine it is holding cannot be
 * freed and the wait for it cannot be allowed to outlast the stop. Returns
 * non-zero when the listener fails. */
int me_serve(const me_serve_opts *o);

/* ---------------------------------------------------------------- threads */

/* me_task_fn is declared with the other core types, at the top of this header. */

/* Thread count meaning "however many this machine should serve with", which is
 * NOT "every cpu I am allowed to run on". A dispatch returns when its last
 * thread returns, and the workers spin rather than sleep, so a pool as wide as
 * the cpu count has no core left for anything else on the host: one competing
 * runnable task preempts a spinning worker and the barrier waits for a scheduler
 * timeslice. Measured on this host (20 cpus) with `make pool`, back-to-back
 * trivial dispatches:
 *
 *     threads 20   median 69 us, worst 2487 us   (one run: median 2868 us)
 *     threads 19   median 1.6 us, worst  2.0 us
 *     threads 18   median 1.5 us, worst  1.9 us
 *
 * Forty to two thousand times the cost of the same handshake, for the last
 * core. With the ~800 dispatches a token makes that is tens of milliseconds a
 * step, and it is: the same binary, corpus and weights score identically at 20 and
 * 19 threads (nll 2.2425, 32/63 argmax hits) and take 125.2 ms and 106.2 ms a
 * token; 18 threads is 106.6 and 16 is 107.6, so the plateau below the cliff is
 * flat and one core is the whole reservation. Pass ME_THREADS_AUTO to keep the
 * engine's choice; an explicit count is honoured exactly, so `--threads 20` still
 * means 20, and the benches take `--threads auto` for the same reason.
 *
 * The pool names no cpus, which is the other half of that measurement: the
 * scheduler places the workers, and confining them is worse. ME_PIN=1 builds the
 * cpu list from `cpu_capacity`, highest first, and pins every worker to one entry
 * of it - the only configuration in which "the core the engine left out is a slow
 * one" describes the engine at all. It is off because it is slower: hot-dispatch
 * median 2.1 and 2.9 us unpinned against 5.7 and 4.8 pinned, and 4.9 against 6.2 at
 * the full mask (two runs each, `ME_PIN=1 ./bin/me-bench-pool auto 120`);
 * docs/DESIGN.md §12 is the write-up.
 */
#define ME_THREADS_AUTO (-1)

int me_pool_init(int nthreads, const int *cpus, int ncpus);
void me_pool_run(me_task_fn fn, void *arg, int nthreads);
void me_pool_shutdown(void);
int me_pool_size(void);
/* CPUs this process may run on (affinity mask, so a cpuset-limited host is
 * measured honestly), or the online count if the mask cannot be read. */
int me_cpus(void);
/* What me_pool_init(ME_THREADS_AUTO) would pick: me_cpus() - 1, never below 1,
 * and no reservation at all on a machine too small for one to matter. */
int me_pool_recommended(void);

/* A stage graph run as one dispatch.
 *
 * me_pool_run is one task sliced over the pool, and a layer is made of a good
 * many of them: a chunk's expert stage alone is seven dispatches, each ending in
 * a hand-back that charges the slowest thread of the stage that just finished to
 * every thread of the one about to start. An item is a task that says what it
 * depends on. One dispatch of a set of items runs anything whose predecessors
 * have finished, on whatever threads are free, so the hand-backs between stages
 * that never needed ordering go away, and a stage with less work than threads
 * lends the rest of them to a stage that has more instead of parking them.
 *
 * An item runs each of its slots 0..nthreads-1 exactly once, as fn(arg, slot,
 * nthreads) - the contract of me_pool_run, so a task that keys its scratch by
 * tid needs no change. `deps` is a mask of items all of whose slots have to have
 * run before any slot of this one may; a stage independent of everything has
 * deps 0 and starts immediately. Item order is a preference and nothing more: a
 * worker takes the lowest-numbered ready slot it can see, which keeps the wide or
 * the slow stage on the most threads without any of them waiting for a turn.
 *
 * Two rules the caller owns. The items and their args live in the caller, so they
 * have to outlive the call, exactly as with me_pool_run. And a cycle in `deps`
 * never finishes: nothing here detects one, so a caller that builds a graph built
 * an acyclic one. nthreads is clamped to the pool, as before. */
void me_pool_run_items(const me_pool_item *items, int nitems);

/* Where a pass spends the pool, counted by the master (ideas.md §10.2). Off by
 * default and two clock reads a dispatch when on: `dispatches` is how many asks a
 * stage made, `seconds` the wall from publishing each one to its last answer, `own`
 * the master's own slice inside that, and `tail` the master waiting for the slowest
 * worker after it - the barrier the bus sits idle behind. A pass's time outside
 * `seconds` is serial: the master's work while nineteen threads spin. */
typedef struct {
    long dispatches;
    double seconds, own, tail;
    /* Inside stage-graph dispatches only: thread-seconds spent running items, against
     * threads x wall of those dispatches. Their ratio is how busy the pool was in a graph,
     * which the master's tail cannot see because the master is a worker of the graph too. */
    double item_busy, item_capacity;
} me_pool_stats;
void me_pool_stats_enable(int on);
void me_pool_stats_get(me_pool_stats *out);

/* Split [0, n) into one contiguous range of equal size for each thread.
 *
 * Equal, deliberately. A dispatch ends when its last thread ends, so on a part
 * whose cores differ in speed - this host has P-cores whose cpu_capacity is 1.30x
 * the E-cores' - charging rows by that number looks free and costs the same 30%
 * on any dispatch big enough to saturate the memory fabric, which every weight
 * read in a decode step is. `bin/me-bench-moe`'s dispatch-width table is the
 * measurement, and it ends with the even split at the streaming ceiling of
 * bench_kern and the weighted one 12-15% under it for both expert types. The
 * summary line `me_slice_summary` prints is what the startup banner reports, so
 * the policy in force is visible in a log.
 *
 * ME_SLICE=capacity restores the cpu_capacity weighting, which is the right ruler
 * only where arithmetic is the limit: a pool narrower than the machine's memory
 * ceiling, or a kernel whose cost is ALU rather than bytes. Ranges are
 * non-overlapping, exhaustive, identical for every thread that asks about a given
 * (n, nthreads), and fall back to equal when no table exists. */
void me_slice(long n, int tid, int nthreads, long *lo, long *hi);
/* One-line description of the table, for the startup banner. Returns BUF. */
const char *me_slice_summary(char *buf, size_t buflen);

/* ------------------------------------------------------------------ memory */

void *me_alloc_huge(size_t n);
void me_free_huge(void *p, size_t n);
/* Backing for a large private arena that holds model bytes. ME_STAGE_HUGE asks
 * for a hugetlb pool, ME_STAGE_RAM for ordinary anonymous pages, and
 * ME_STAGE_THP layers 2 MiB transparent huge pages on top of whichever backing
 * was used. *how names what was actually obtained, which is not necessarily
 * what was asked for. NULL on failure. */
void *me_alloc_backed(size_t n, unsigned flags, const char **how);
/* Map a model-sized arena out of a file in DIR: hugetlbfs when DIR is a
 * hugetlbfs mount, tmpfs when it is a tmpfs one. Either way the bytes outlive
 * the process, so a restart inherits the checkpoint instead of reading it
 * again. Creates the file at n bytes when absent; an existing file of a
 * different size is a leftover from another checkpoint and is replaced. The
 * file is deliberately not unlinked, and *fresh says whether the bytes in it
 * are new (and therefore still need to be read) or inherited. */
void *me_alloc_arena_file(const char *dir, const char *name, size_t n, int *fresh);

/* Pin against reclaim. 0 when the range is really locked (memlock is unlimited
 * here), negative errno otherwise - a caller that prints a residency claim must
 * call this rather than assume. */
int me_lock_resident(void *p, size_t n);
size_t me_mem_available_mib(void);
size_t me_huge_free_mib(size_t page_mib);
void me_madvise_seq(const void *p, size_t n);
void me_prefault(void *p, size_t n, int nthreads);
long me_page_size(void);

/* Hard fuse. Arms a wall-clock deadline; when it fires the process writes one
 * line to stderr and _exit()s with status 124. Any binary that touches the
 * 87 GiB checkpoint must arm this first: an unbounded run on a spinning disk
 * is indistinguishable from a hang, and a hang wastes more time than a
 * deliberately failed measurement. Pass 0 to disarm. */
void me_fuse(int seconds);

static inline size_t me_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

#ifdef __cplusplus
}
#endif
#endif /* ME_H */
