/*****************************************************************************
 * gpu.h: GPU candidate generation for the hybrid x264 fork
 *****************************************************************************
 * This module never makes the final coding decision.  It returns a small
 * list of integer-pel motion vectors per macroblock; the unmodified x264
 * rate-distortion code evaluates them against the real reconstructed
 * reference and remains the only authority on the output bitstream.
 *
 * common/gpu.c is the dispatcher for the public API below; the actual
 * implementations live in common/gpu_cuda.cpp + common/gpu_kernels.cu (CUDA)
 * and common/gpu_cl.c (OpenCL); selected by x264_gpu_create()'s backend argument.
 *****************************************************************************/

#ifndef X264_GPU_H
#define X264_GPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define X264_GPU_MAX_REFS  4
#define X264_GPU_CANDS     4
#define X264_GPU_CACHE     8

/* Backend selection for x264_gpu_create(). */
#define X264_GPU_BACKEND_AUTO   0   /* CUDA first, then OpenCL */
#define X264_GPU_BACKEND_CUDA   1
#define X264_GPU_BACKEND_OPENCL 2

/* Fork-private GPU configuration.  These values deliberately live OUTSIDE
 * x264_param_t: extending the public struct changes its layout/size and
 * breaks libx264 ABI compatibility with applications built against stock
 * x264.h.  They are stored in the internal buffer behind param->opaque and
 * copied into x264_t at encoder creation. */
typedef struct x264_gpu_config_t
{
    int i_gpu_me;          /* --gpu-me */
    int i_gpu_la;          /* --gpu-lookahead */
    int i_gpu_me_range;    /* --gpu-me-range */
    int i_gpu_me_radius;   /* --gpu-me-radius */
    int i_gpu_me_refs;     /* --gpu-me-refs */
    int i_gpu_me_device;   /* --gpu-me-device */
    int i_gpu_me_backend;  /* --gpu-me-backend */
    uint32_t set_mask;     /* which options were explicitly set on the CLI */
} x264_gpu_config_t;

struct x264_param_t;

/* Read the configuration from param->opaque, or return the defaults when no
 * internal buffer has been allocated.  The returned pointer must not be
 * freed.  x264_gpu_config_mutable() allocates the internal buffer if needed
 * and returns the writable configuration (NULL only on allocation failure). */
const x264_gpu_config_t *x264_gpu_config_get( const struct x264_param_t *param );
x264_gpu_config_t *x264_gpu_config_mutable( struct x264_param_t *param );
/* Apply X264_GPU_ME / X264_GPU_LOOKAHEAD / X264_GPU_BACKEND (and optional
 * X264_GPU_ME_RANGE / RADIUS / REFS / DEVICE) to fields that were not
 * explicitly set on the CLI.  CLI options always take precedence. */
void x264_gpu_config_apply_env( x264_gpu_config_t *config );

#define X264_GPU_SET_ME       (1u << 0)
#define X264_GPU_SET_LA       (1u << 1)
#define X264_GPU_SET_RANGE    (1u << 2)
#define X264_GPU_SET_RADIUS   (1u << 3)
#define X264_GPU_SET_REFS     (1u << 4)
#define X264_GPU_SET_DEVICE   (1u << 5)
#define X264_GPU_SET_BACKEND  (1u << 6)

typedef struct
{
    int16_t  mv[2];   /* full-pel, relative to the block origin */
    uint32_t sad;     /* integer SAD that produced the candidate */
} x264_gpu_cand_t;

typedef struct x264_gpu_frame_t x264_gpu_frame_t;

/* Every backend's frame object starts with this header so that the
 * dispatcher can find the owning backend from an opaque frame pointer. */
typedef struct
{
    int backend;      /* X264_GPU_BACKEND_* */
} x264_gpu_frame_header_t;

typedef struct x264_gpu_backend_t
{
    int id;              /* X264_GPU_BACKEND_* */
    const char *name_id; /* "cuda" / "opencl" */
    int      (*available)( void );
    void *   (*create)( int width, int height, int max_refs, int device, int bit_depth );
    void     (*destroy)( void *ctx );
    const char *(*name)( void );
    x264_gpu_frame_t *(*frame_alloc)( int mbw, int mbh, int nref0, int nref1 );
    void     (*frame_free)( x264_gpu_frame_t *frame );
    int      (*analyze)( void *ctx, x264_gpu_frame_t *frame,
                         const void *cur, int cur_stride,
                         void *const refs0[], const int64_t ref_ids0[], const int stride0[], int nref0,
                         void *const refs1[], const int64_t ref_ids1[], const int stride1[], int nref1,
                         int range, int radius );
    int      (*analyze_async)( void *ctx, x264_gpu_frame_t *frame,
                               const void *cur, int cur_stride,
                               void *const refs0[], const int64_t ref_ids0[], const int stride0[], int nref0,
                               void *const refs1[], const int64_t ref_ids1[], const int stride1[], int nref1,
                               int range, int radius );
    int      (*finish)( void *ctx );
    int      (*is_pending)( void *ctx, const x264_gpu_frame_t *frame );
    int      (*pending_any)( void *ctx );
    const x264_gpu_cand_t *(*frame_get)( const x264_gpu_frame_t *frame,
                                         int list, const void *ref_plane, int64_t ref_id,
                                         int mbx, int mby, int *count );
    int      (*frame_covers)( const x264_gpu_frame_t *frame,
                              int list, const void *ref_plane, int64_t ref_id );
} x264_gpu_backend_t;

/* Backend instances (defined in gpu_cuda.cpp / gpu_cl.c). */
extern const x264_gpu_backend_t x264_gpu_backend_cuda;
extern const x264_gpu_backend_t x264_gpu_backend_cl;

/* Create a candidate generator on the requested backend (0 = auto).
 * bit_depth is the encoder's pixel depth (8, or 10 with two-byte pixels).
 * Returns NULL when the selected backend is unavailable or init fails. */
void *x264_gpu_create( int width, int height, int max_refs, int device, int backend, int bit_depth );
void  x264_gpu_destroy( void *ctx );
/* After an analysis failure, try to continue on the other backend (retires
 * the failing backend; at most one switch).  Returns 0 on success.  The
 * caller must have released frames it still holds before switching. */
int   x264_gpu_fallback( void *ctx );
/* Human-readable name of the active backend/device ("" when none). */
const char *x264_gpu_name( void *ctx );
/* Backend id of a completed create() (for logging). */
const char *x264_gpu_backend_id( void *ctx );

x264_gpu_frame_t *x264_gpu_frame_alloc( void *ctx, int mbw, int mbh, int nref0, int nref1 );
void              x264_gpu_frame_free( x264_gpu_frame_t *frame );

/* Upload the current picture and the references, run the coarse-to-fine
 * search, and fill the frame's candidate arrays.  The planes are in the
 * encoder's pixel format (8-bit or two-byte high-depth pixels) and the
 * strides are in pixels.  ref_ids are opaque keys (identifying the reference
 * content together with the plane pointer) used to cache reference planes on
 * the device.  Returns 0 on success. */
int x264_gpu_analyze( void *ctx, x264_gpu_frame_t *frame,
                      const void *cur, int cur_stride,
                      void *const refs0[], const int64_t ref_ids0[], const int stride0[], int nref0,
                      void *const refs1[], const int64_t ref_ids1[], const int stride1[], int nref1,
                      int range, int radius );

/* Asynchronous (prefetch) variant of x264_gpu_analyze: launches the same work
 * but returns before the results are ready.  The candidates become visible
 * only after x264_gpu_finish(), which also refuses to publish work whose
 * references no longer match.  At most one analysis may be in flight. */
int x264_gpu_analyze_async( void *ctx, x264_gpu_frame_t *frame,
                            const void *cur, int cur_stride,
                            void *const refs0[], const int64_t ref_ids0[], const int stride0[], int nref0,
                            void *const refs1[], const int64_t ref_ids1[], const int stride1[], int nref1,
                            int range, int radius );

/* Wait for an in-flight analysis and publish its results (nfilled).  Returns
 * 0 when there was nothing pending or the wait succeeded, -1 on failure. */
int x264_gpu_finish( void *ctx );
/* 1 when `frame` currently has an analysis in flight. */
int x264_gpu_is_pending( void *ctx, const x264_gpu_frame_t *frame );
/* 1 when any analysis is in flight. */
int x264_gpu_pending_any( void *ctx );

/* Candidate lookup used by me.c.  The reference is identified by the
 * reference frame's luma plane pointer and its i_frame, so candidates remain
 * usable even when the analysis was launched for a predicted reference set.
 * Returns NULL when this list/reference/MB has no candidates (unsupported
 * size, reference not analysed, ...). */
const x264_gpu_cand_t *x264_gpu_frame_get( const x264_gpu_frame_t *frame,
                                           int list, const void *ref_plane, int64_t ref_id,
                                           int mbx, int mby, int *count );

/* 1 when a candidate slot for (list, ref_plane, ref_id) exists. */
int x264_gpu_frame_covers( const x264_gpu_frame_t *frame,
                           int list, const void *ref_plane, int64_t ref_id );

/* ---------------- lookahead (lowres) acceleration -------------------------
 * A second, smaller context that accelerates the slicetype lookahead's
 * lowres analysis.  Two operating modes:
 *   exact (1): the GPU precomputes exactly the values the CPU path would
 *              compute (raw intra costs and exhaustive fpel SAD tables), so
 *              the CPU lookahead keeps making identical decisions and the
 *              output stays bit-identical to the CPU lookahead.  Any GPU
 *              failure degrades to the CPU computing those values itself,
 *              which is still exact.
 *   fast  (2): the GPU also makes the motion decisions; the output may
 *              differ from the CPU lookahead (like the stock --opencl
 *              lookahead), but stays deterministic.                     */

typedef struct x264_gpu_la_backend_t
{
    int id;              /* X264_GPU_BACKEND_* */
    const char *name_id; /* "cuda" / "opencl" */
    int      (*available)( void );
    void *   (*create)( int mbw, int mbh, int device, int bit_depth );
    void     (*destroy)( void *ctx );
    const char *(*name)( void );
    /* Fill out[i_mb_xy] with the RAW lookahead intra cost of every MB (the
     * minimum predictor SATD/SAD of the 8x8 lowres block, before the depth
     * shift and penalty the CPU applies).  base is the padded plane storage,
     * base_off the offset of the plane origin from it in pixels, stride the
     * full padded stride in pixels and rows the number of rows to upload
     * from base (covering the origin row and everything the kernels read). */
    int      (*intra)( void *ctx, const void *base, int base_off, int stride, int rows,
                       int b_satd, int *out );
    /* Fill out[(mb*(2R+1) + (dy+R))*(2R+1) + (dx+R)] with the 8x8 SAD (or
     * SATD when b_satd is set, matching mbcmp_init's fpelcmp) between fenc's
     * MB and the ref plane displaced by (dx,dy), for every MB and all
     * |dx|,|dy| <= R.  Returns the host buffer holding the table, or NULL on
     * failure.  The buffer stays valid until the next table call on the same
     * context slot. */
    uint16_t *(*table)( void *ctx, const void *fenc_base, int fenc_off, int fenc_stride,
                        const void *ref_base, int ref_off, int ref_stride, int rows, int R,
                        int b_satd );
    /* Fast mode only: propose an integer-pel start vector per MB from a
     * deterministic hierarchical search.  out[mb*4..] = { int16 mvx, int16
     * mvy, uint16 sad, pad }.  flo/fhi are the frame-level full-pel MV range
     * (matching the CPU's mv_limit_fpel edges).  Returns the host buffer or
     * NULL on failure (the CPU then runs its own search).  The buffer stays
     * valid until the next search call on the same context slot. */
    uint16_t *(*search)( void *ctx, const void *fenc_base, int fenc_off, int fenc_stride,
                         const void *ref_base, int ref_off, int ref_stride, int rows,
                         int flo, int fhi );
} x264_gpu_la_backend_t;

/* Backend instances (defined in gpu_cuda.cpp / gpu_cl.c). */
extern const x264_gpu_la_backend_t x264_gpu_la_backend_cuda;
extern const x264_gpu_la_backend_t x264_gpu_la_backend_cl;

void *x264_gpu_la_create( int mbw, int mbh, int device, int backend, int bit_depth );
void  x264_gpu_la_destroy( void *ctx );
const char *x264_gpu_la_name( void *ctx );
const char *x264_gpu_la_backend_id( void *ctx );
int   x264_gpu_la_intra( void *ctx, const void *base, int base_off, int stride, int rows,
                         int b_satd, int *out );
/* buf points into a small ring inside the context (cycled automatically);
 * each returned buffer remains readable until the ring wraps. */
uint16_t *x264_gpu_la_table( void *ctx, const void *fenc_base, int fenc_off, int fenc_stride,
                             const void *ref_base, int ref_off, int ref_stride, int rows, int R,
                             int b_satd );
uint16_t *x264_gpu_la_search( void *ctx, const void *fenc_base, int fenc_off, int fenc_stride,
                              const void *ref_base, int ref_off, int ref_stride, int rows,
                              int flo, int fhi );

#ifdef __cplusplus
}
#endif

#endif
