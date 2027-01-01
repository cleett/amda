#ifndef AMDA_CUBLAS_H
#define AMDA_CUBLAS_H

#ifndef CUBLAS_VER_MAJOR
#define CUBLAS_VER_MAJOR 12
#endif
#ifndef CUBLAS_VER_MINOR
#define CUBLAS_VER_MINOR 8
#endif
#ifndef CUBLAS_VER_PATCH
#define CUBLAS_VER_PATCH 0
#endif

#include "amda_cuda.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cublasContext *cublasHandle_t;

typedef enum cublasStatus_t_enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15
} cublasStatus_t;

typedef enum cublasOperation_t_enum {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2
} cublasOperation_t;

typedef enum cublasMath_t_enum {
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_TENSOR_OP_MATH = 1,
    CUBLAS_PEDANTIC_MATH = 2,
    CUBLAS_TF32_TENSOR_OP_MATH = 3,
    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
} cublasMath_t;

typedef enum cudaDataType_t_enum {
    CUDA_R_32F = 0,
    CUDA_R_64F = 1,
    CUDA_R_16F = 2,
    CUDA_R_8I = 3,
    CUDA_C_32F = 4,
    CUDA_C_64F = 5,
    CUDA_R_32I = 10,
    CUDA_R_16BF = 14,
    CUDA_R_8F_E4M3 = 28,
    CUDA_R_8F_E5M2 = 29
} cudaDataType_t;

typedef enum cublasComputeType_t_enum {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_16F_PEDANTIC = 65,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC = 69,
    CUBLAS_COMPUTE_64F = 70,
    CUBLAS_COMPUTE_64F_PEDANTIC = 71,
    CUBLAS_COMPUTE_32I = 72,
    CUBLAS_COMPUTE_32I_PEDANTIC = 73,
    CUBLAS_COMPUTE_32F_FAST_16F = 74,
    CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77
} cublasComputeType_t;

typedef enum cublasGemmAlgo_t_enum {
    CUBLAS_GEMM_DFALT = -1,
    CUBLAS_GEMM_DEFAULT = -1,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
} cublasGemmAlgo_t;

typedef enum cublasAtomicsMode_t_enum {
    CUBLAS_ATOMICS_NOT_ALLOWED = 0,
    CUBLAS_ATOMICS_ALLOWED = 1
} cublasAtomicsMode_t;

typedef enum cublasPointerMode_enum {
    CUBLAS_POINTER_MODE_HOST = 0,
    CUBLAS_POINTER_MODE_DEVICE = 1
} cublasPointerMode_t;

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle);
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle);
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId);
cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t *streamId);
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode);
cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode);
cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void *workspace, size_t workspaceSizeInBytes);
cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t mode);
cublasStatus_t cublasGetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t *mode);
cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t mode);
cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t handle, cublasPointerMode_t *mode);
cublasStatus_t cublasLoggerConfigure(
    int logIsOn,
    int logToStdOut,
    int logToStdErr,
    const char *logFileName
);
const char *cublasGetStatusName(cublasStatus_t status);
const char *cublasGetStatusString(cublasStatus_t status);
cublasStatus_t cublasGetVersion_v2(cublasHandle_t handle, int *version);

cublasStatus_t cublasSgemv_v2(
    cublasHandle_t handle,
    cublasOperation_t trans,
    int m, int n,
    const float *alpha,
    const float *A, int lda,
    const float *x, int incx,
    const float *beta,
    float *y, int incy
);

#define cublasCreate          cublasCreate_v2
#define cublasDestroy         cublasDestroy_v2
#define cublasSetStream       cublasSetStream_v2
#define cublasGetStream       cublasGetStream_v2
#define cublasSetWorkspace    cublasSetWorkspace_v2
#define cublasSetPointerMode  cublasSetPointerMode_v2
#define cublasGetPointerMode  cublasGetPointerMode_v2
#define cublasGetVersion      cublasGetVersion_v2
#define cublasSgemv           cublasSgemv_v2
#define cublasSgemm           cublasSgemm_v2
#define cublasDgemm           cublasDgemm_v2
#define cublasCgemm           cublasCgemm_v2
#define cublasZgemm           cublasZgemm_v2
#define cublasSgemm_64        cublasSgemm_v2_64
#define cublasDgemm_64        cublasDgemm_v2_64
#define cublasCgemm_64        cublasCgemm_v2_64
#define cublasZgemm_64        cublasZgemm_v2_64

cublasStatus_t cublasSgemm_v2(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda,
    const float *B, int ldb,
    const float *beta,
    float *C, int ldc
);

cublasStatus_t cublasHgemm(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const void *alpha,
    const void *A, int lda,
    const void *B, int ldb,
    const void *beta,
    void *C, int ldc
);

cublasStatus_t cublasSgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const float *alpha,
    const float *A, int lda, long long int strideA,
    const float *B, int ldb, long long int strideB,
    const float *beta,
    float *C, int ldc, long long int strideC,
    int batchCount
);

cublasStatus_t cublasGemmEx(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const void *alpha,
    const void *A, cudaDataType_t Atype, int lda,
    const void *B, cudaDataType_t Btype, int ldb,
    const void *beta,
    void *C, cudaDataType_t Ctype, int ldc,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo
);

cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const void *alpha,
    const void *A, cudaDataType_t Atype, int lda, long long int strideA,
    const void *B, cudaDataType_t Btype, int ldb, long long int strideB,
    const void *beta,
    void *C, cudaDataType_t Ctype, int ldc, long long int strideC,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo
);

typedef void *cublasLtHandle_t;
typedef void *cublasLtMatmulDesc_t;
typedef void *cublasLtMatrixLayout_t;
typedef void *cublasLtMatmulPreference_t;

typedef enum cublasLtOrder_enum {
    CUBLASLT_ORDER_COL = 0,
    CUBLASLT_ORDER_ROW = 1,
    CUBLASLT_ORDER_COL32 = 2,
    CUBLASLT_ORDER_COL4_4R2_8C = 3,
    CUBLASLT_ORDER_COL32_2R_4R4 = 4
} cublasLtOrder_t;

typedef enum cublasLtMatmulDescAttributes_enum {
    CUBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0,
    CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1,
    CUBLASLT_MATMUL_DESC_POINTER_MODE = 2,
    CUBLASLT_MATMUL_DESC_TRANSA = 3,
    CUBLASLT_MATMUL_DESC_TRANSB = 4,
    CUBLASLT_MATMUL_DESC_TRANSC = 5,
    CUBLASLT_MATMUL_DESC_FILL_MODE = 6,
    CUBLASLT_MATMUL_DESC_EPILOGUE = 7,
    CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8,
    CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE = 10,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 11,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 12,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE = 13,
    CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE = 14,
    CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET = 15,
    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
    CUBLASLT_MATMUL_DESC_C_SCALE_POINTER = 19,
    CUBLASLT_MATMUL_DESC_D_SCALE_POINTER = 20,
    CUBLASLT_MATMUL_DESC_AMAX_D_POINTER = 21,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE = 22,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER = 23,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_AMAX_POINTER = 24,
    CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25,
    CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26,
    CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,
    CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32,
    CUBLASLT_MATMUL_DESC_C_SCALE_MODE = 33,
    CUBLASLT_MATMUL_DESC_D_SCALE_MODE = 34,
    CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_MODE = 35
} cublasLtMatmulDescAttributes_t;

typedef enum cublasLtEpilogue_enum {
    CUBLASLT_EPILOGUE_DEFAULT = 1,
    CUBLASLT_EPILOGUE_RELU = 2,
    CUBLASLT_EPILOGUE_BIAS = 4,
    CUBLASLT_EPILOGUE_RELU_BIAS = 6,
    CUBLASLT_EPILOGUE_GELU = 32,
    CUBLASLT_EPILOGUE_GELU_BIAS = 36
} cublasLtEpilogue_t;

typedef enum cublasLtMatrixLayoutAttribute_enum {
    CUBLASLT_MATRIX_LAYOUT_TYPE = 0,
    CUBLASLT_MATRIX_LAYOUT_ORDER = 1,
    CUBLASLT_MATRIX_LAYOUT_ROWS = 2,
    CUBLASLT_MATRIX_LAYOUT_COLS = 3,
    CUBLASLT_MATRIX_LAYOUT_LD = 4,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6
} cublasLtMatrixLayoutAttribute_t;

typedef enum cublasLtMatmulPreferenceAttributes_enum {
    CUBLASLT_MATMUL_PREF_SEARCH_MODE = 0,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = 2,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES = 3,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES = 4,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES = 5,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES = 6,
    CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT = 7,
    CUBLASLT_MATMUL_PREF_IMPL_MASK = 8
} cublasLtMatmulPreferenceAttributes_t;

typedef struct cublasLtMatmulAlgo_st {
    uint64_t data[8];
} cublasLtMatmulAlgo_t;

typedef struct cublasLtMatmulHeuristicResult_st {
    cublasLtMatmulAlgo_t algo;
    size_t workspaceSize;
    cublasStatus_t state;
    float wavesCount;
    int reserved[4];
} cublasLtMatmulHeuristicResult_t;

cublasStatus_t cublasSgemmBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const float *alpha,
    const float *const Aarray[],
    int lda,
    const float *const Barray[],
    int ldb,
    const float *beta,
    float *const Carray[],
    int ldc,
    int batchCount
);

cublasStatus_t cublasHgemmBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *const Aarray[],
    int lda,
    const void *const Barray[],
    int ldb,
    const void *beta,
    void *const Carray[],
    int ldc,
    int batchCount
);

cublasStatus_t cublasHgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *A,
    int lda,
    long long int strideA,
    const void *B,
    int ldb,
    long long int strideB,
    const void *beta,
    void *C,
    int ldc,
    long long int strideC,
    int batchCount
);

cublasStatus_t cublasGemmBatchedEx(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    const void *alpha,
    const void *const Aarray[],
    cudaDataType_t Atype,
    int lda,
    const void *const Barray[],
    cudaDataType_t Btype,
    int ldb,
    const void *beta,
    void *const Carray[],
    cudaDataType_t Ctype,
    int ldc,
    int batchCount,
    cublasComputeType_t computeType,
    cublasGemmAlgo_t algo
);

cublasStatus_t cublasDgemm_v2(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double *alpha,
    const double *A, int lda,
    const double *B, int ldb,
    const double *beta,
    double *C, int ldc
);
cublasStatus_t cublasDgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double *alpha,
    const double *A, int lda, long long int strideA,
    const double *B, int ldb, long long int strideB,
    const double *beta,
    double *C, int ldc, long long int strideC,
    int batchCount
);
cublasStatus_t cublasDgemmBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const double *alpha,
    const double *const Aarray[], int lda,
    const double *const Barray[], int ldb,
    const double *beta,
    double *const Carray[], int ldc,
    int batchCount
);

cublasStatus_t cublasCgemm_v2(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const cuComplex *alpha,
    const cuComplex *A, int lda,
    const cuComplex *B, int ldb,
    const cuComplex *beta,
    cuComplex *C, int ldc
);
cublasStatus_t cublasCgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const cuComplex *alpha,
    const cuComplex *A, int lda, long long int strideA,
    const cuComplex *B, int ldb, long long int strideB,
    const cuComplex *beta,
    cuComplex *C, int ldc, long long int strideC,
    int batchCount
);
cublasStatus_t cublasCgemmBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const cuComplex *alpha,
    const cuComplex *const Aarray[], int lda,
    const cuComplex *const Barray[], int ldb,
    const cuComplex *beta,
    cuComplex *const Carray[], int ldc,
    int batchCount
);

cublasStatus_t cublasZgemm_v2(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const cuDoubleComplex *alpha,
    const cuDoubleComplex *A, int lda,
    const cuDoubleComplex *B, int ldb,
    const cuDoubleComplex *beta,
    cuDoubleComplex *C, int ldc
);
cublasStatus_t cublasZgemmStridedBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const cuDoubleComplex *alpha,
    const cuDoubleComplex *A, int lda, long long int strideA,
    const cuDoubleComplex *B, int ldb, long long int strideB,
    const cuDoubleComplex *beta,
    cuDoubleComplex *C, int ldc, long long int strideC,
    int batchCount
);
cublasStatus_t cublasZgemmBatched(
    cublasHandle_t handle,
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m, int n, int k,
    const cuDoubleComplex *alpha,
    const cuDoubleComplex *const Aarray[], int lda,
    const cuDoubleComplex *const Barray[], int ldb,
    const cuDoubleComplex *beta,
    cuDoubleComplex *const Carray[], int ldc,
    int batchCount
);

/* ILP64 (_64) GEMM exports implemented in crates/amda-cublas/src/aten_blas.rs */
cublasStatus_t cublasSgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const float *alpha, const float *A, int64_t lda,
    const float *B, int64_t ldb,
    const float *beta, float *C, int64_t ldc
);
cublasStatus_t cublasDgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const double *alpha, const double *A, int64_t lda,
    const double *B, int64_t ldb,
    const double *beta, double *C, int64_t ldc
);
cublasStatus_t cublasCgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const cuComplex *alpha, const cuComplex *A, int64_t lda,
    const cuComplex *B, int64_t ldb,
    const cuComplex *beta, cuComplex *C, int64_t ldc
);
cublasStatus_t cublasZgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const cuDoubleComplex *alpha, const cuDoubleComplex *A, int64_t lda,
    const cuDoubleComplex *B, int64_t ldb,
    const cuDoubleComplex *beta, cuDoubleComplex *C, int64_t ldc
);
cublasStatus_t cublasHgemm_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *A, int64_t lda,
    const void *B, int64_t ldb,
    const void *beta, void *C, int64_t ldc
);
cublasStatus_t cublasGemmEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *A, cudaDataType_t Atype, int64_t lda,
    const void *B, cudaDataType_t Btype, int64_t ldb,
    const void *beta, void *C, cudaDataType_t Ctype, int64_t ldc,
    cublasComputeType_t computeType, cublasGemmAlgo_t algo
);

cublasStatus_t cublasSgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const float *alpha, const float *const Aarray[], int64_t lda,
    const float *const Barray[], int64_t ldb,
    const float *beta, float *const Carray[], int64_t ldc,
    int64_t batchCount
);
cublasStatus_t cublasDgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const double *alpha, const double *const Aarray[], int64_t lda,
    const double *const Barray[], int64_t ldb,
    const double *beta, double *const Carray[], int64_t ldc,
    int64_t batchCount
);
cublasStatus_t cublasCgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const cuComplex *alpha, const cuComplex *const Aarray[], int64_t lda,
    const cuComplex *const Barray[], int64_t ldb,
    const cuComplex *beta, cuComplex *const Carray[], int64_t ldc,
    int64_t batchCount
);
cublasStatus_t cublasZgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const cuDoubleComplex *alpha, const cuDoubleComplex *const Aarray[], int64_t lda,
    const cuDoubleComplex *const Barray[], int64_t ldb,
    const cuDoubleComplex *beta, cuDoubleComplex *const Carray[], int64_t ldc,
    int64_t batchCount
);
cublasStatus_t cublasHgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *const Aarray[], int64_t lda,
    const void *const Barray[], int64_t ldb,
    const void *beta, void *const Carray[], int64_t ldc,
    int64_t batchCount
);
cublasStatus_t cublasGemmBatchedEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *const Aarray[], cudaDataType_t Atype, int64_t lda,
    const void *const Barray[], cudaDataType_t Btype, int64_t ldb,
    const void *beta, void *const Carray[], cudaDataType_t Ctype, int64_t ldc,
    int64_t batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo
);

cublasStatus_t cublasSgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const float *alpha, const float *A, int64_t lda, int64_t strideA,
    const float *B, int64_t ldb, int64_t strideB,
    const float *beta, float *C, int64_t ldc, int64_t strideC,
    int64_t batchCount
);
cublasStatus_t cublasDgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const double *alpha, const double *A, int64_t lda, int64_t strideA,
    const double *B, int64_t ldb, int64_t strideB,
    const double *beta, double *C, int64_t ldc, int64_t strideC,
    int64_t batchCount
);
cublasStatus_t cublasCgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const cuComplex *alpha, const cuComplex *A, int64_t lda, int64_t strideA,
    const cuComplex *B, int64_t ldb, int64_t strideB,
    const cuComplex *beta, cuComplex *C, int64_t ldc, int64_t strideC,
    int64_t batchCount
);
cublasStatus_t cublasZgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const cuDoubleComplex *alpha, const cuDoubleComplex *A, int64_t lda, int64_t strideA,
    const cuDoubleComplex *B, int64_t ldb, int64_t strideB,
    const cuDoubleComplex *beta, cuDoubleComplex *C, int64_t ldc, int64_t strideC,
    int64_t batchCount
);
cublasStatus_t cublasHgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *A, int64_t lda, int64_t strideA,
    const void *B, int64_t ldb, int64_t strideB,
    const void *beta, void *C, int64_t ldc, int64_t strideC,
    int64_t batchCount
);
cublasStatus_t cublasGemmStridedBatchedEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k,
    const void *alpha, const void *A, cudaDataType_t Atype, int64_t lda, int64_t strideA,
    const void *B, cudaDataType_t Btype, int64_t ldb, int64_t strideB,
    const void *beta, void *C, cudaDataType_t Ctype, int64_t ldc, int64_t strideC,
    int64_t batchCount, cublasComputeType_t computeType, cublasGemmAlgo_t algo
);

cublasStatus_t cublasLtCreate(cublasLtHandle_t *lightHandle);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t lightHandle);

cublasStatus_t cublasLtMatmulDescCreate(
    cublasLtMatmulDesc_t *matmulDesc,
    cublasComputeType_t computeType,
    cudaDataType_t scaleType
);
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc);
cublasStatus_t cublasLtMatmulDescSetAttribute(
    cublasLtMatmulDesc_t matmulDesc,
    int attr,
    const void *buf,
    size_t sizeInBytes
);
cublasStatus_t cublasLtMatmulDescGetAttribute(
    cublasLtMatmulDesc_t matmulDesc,
    int attr,
    void *buf,
    size_t sizeInBytes,
    size_t *sizeWritten
);

cublasStatus_t cublasLtMatrixLayoutCreate(
    cublasLtMatrixLayout_t *matLayout,
    cudaDataType_t dataType,
    uint64_t rows,
    uint64_t cols,
    int64_t ld
);
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout);
cublasStatus_t cublasLtMatrixLayoutSetAttribute(
    cublasLtMatrixLayout_t matLayout,
    int attr,
    const void *buf,
    size_t sizeInBytes
);
cublasStatus_t cublasLtMatrixLayoutGetAttribute(
    cublasLtMatrixLayout_t matLayout,
    int attr,
    void *buf,
    size_t sizeInBytes,
    size_t *sizeWritten
);

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref);
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref);
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(
    cublasLtMatmulPreference_t pref,
    int attr,
    const void *buf,
    size_t sizeInBytes
);
cublasStatus_t cublasLtMatmulPreferenceGetAttribute(
    cublasLtMatmulPreference_t pref,
    int attr,
    void *buf,
    size_t sizeInBytes,
    size_t *sizeWritten
);

cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t operationDesc,
    cublasLtMatrixLayout_t Adesc,
    cublasLtMatrixLayout_t Bdesc,
    cublasLtMatrixLayout_t Cdesc,
    cublasLtMatrixLayout_t Ddesc,
    cublasLtMatmulPreference_t preference,
    int requestedAlgoCount,
    cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
    int *returnAlgoCount
);

cublasStatus_t cublasLtMatmulAlgoCapGetAttribute(
    const cublasLtMatmulAlgo_t *algo,
    int attr,
    void *buf,
    size_t sizeInBytes,
    size_t *sizeWritten
);

cublasStatus_t cublasLtMatmulAlgoGetIds(
    cublasLtHandle_t lightHandle,
    int computeType,
    int scaleType,
    int Atype,
    int Btype,
    int Ctype,
    int Dtype,
    int requestedAlgoCount,
    int *algoIdsArray,
    int *returnAlgoCount
);

cublasStatus_t cublasLtMatmul(
    cublasLtHandle_t lightHandle,
    cublasLtMatmulDesc_t computeDesc,
    const void *alpha,
    const void *A,
    cublasLtMatrixLayout_t Adesc,
    const void *B,
    cublasLtMatrixLayout_t Bdesc,
    const void *beta,
    const void *C,
    cublasLtMatrixLayout_t Cdesc,
    void *D,
    cublasLtMatrixLayout_t Ddesc,
    const cublasLtMatmulAlgo_t *algo,
    void *workspace,
    size_t workspaceSizeInBytes,
    cudaStream_t stream
);

/* AMDA Grouped-Query Scaled Dot-Product FlashAttention-2 (BHSD contiguous FP16, head_dim <= 128). */
cublasStatus_t amdaFlashAttentionF16(
    cublasHandle_t handle,
    const void *Q,
    const void *K,
    const void *V,
    void *O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_q,
    int seq_kv,
    int head_dim,
    float scale,
    int causal
);

/* AMDA Grouped-Query Scaled Dot-Product FlashAttention-2 (BHSD contiguous BF16, head_dim <= 128).
 * Returns CUBLAS_STATUS_NOT_SUPPORTED on hardware without a BF16 FlashAttention kernel. */
cublasStatus_t amdaFlashAttentionBf16(
    cublasHandle_t handle,
    const void *Q,
    const void *K,
    const void *V,
    void *O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_q,
    int seq_kv,
    int head_dim,
    float scale,
    int causal
);

/* AMDA PagedAttention (K_cache/V_cache: [num_blocks, nh_kv, block_size, head_dim] FP16 or OCP FP8 E4M3). */
cublasStatus_t amdaFlashAttentionPaged(
    cublasHandle_t handle,
    const void *Q,
    const void *K_cache,
    const void *V_cache,
    void *O,
    const int *block_tables,
    const int *context_lens,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_q,
    int head_dim,
    int block_size,
    int max_blocks_per_seq,
    float scale,
    int causal,
    int kv_is_fp8,
    float k_scale,
    float v_scale
);

/* AMDA Native Wave64/Wave32 Quantized Q4_0 x F32 -> F32 GEMV (18-byte 32-weight Q4_0 blocks). */
cublasStatus_t amdaGemvQ4_0F32(
    cublasHandle_t handle,
    int rows,
    int cols,
    const void *W_q4_0,
    const float *x_f32,
    float *y_f32
);

typedef enum cublasFillMode_t {
    CUBLAS_FILL_MODE_LOWER = 0,
    CUBLAS_FILL_MODE_UPPER = 1,
    CUBLAS_FILL_MODE_FULL = 2
} cublasFillMode_t;

typedef enum cublasDiagType_t {
    CUBLAS_DIAG_NON_UNIT = 0,
    CUBLAS_DIAG_UNIT = 1
} cublasDiagType_t;

typedef enum cublasSideMode_t {
    CUBLAS_SIDE_LEFT = 0,
    CUBLAS_SIDE_RIGHT = 1
} cublasSideMode_t;

cublasStatus_t cublasStrsmBatched(
    cublasHandle_t handle,
    cublasSideMode_t side,
    cublasFillMode_t uplo,
    cublasOperation_t trans,
    cublasDiagType_t diag,
    int m,
    int n,
    const float *alpha,
    const float *const A[],
    int lda,
    float *const B[],
    int ldb,
    int batchCount
);

#ifdef __cplusplus
}
#endif

#endif /* AMDA_CUBLAS_H */
