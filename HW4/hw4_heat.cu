#include <cuda_runtime_api.h>
#include <math.h>
#include <stdlib.h>
#include <sys/time.h>
#include <cusparse_v2.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/sequence.h>

#define gpuCheck(stmt)                                               \
  do {                                                               \
      cudaError_t err = stmt;                                        \
      if (err != cudaSuccess) {                                      \
          printf("ERROR. Failed to run stmt %s\n", #stmt);           \
          break;                                                     \
      }                                                              \
  } while (0)

// Macro to check the cuBLAS status
#define cublasCheck(stmt)                                            \
  do {                                                               \
      cublasStatus_t err = stmt;                                     \
      if (err != CUBLAS_STATUS_SUCCESS) {                            \
          printf("ERROR. Failed to run cuBLAS stmt %s\n", #stmt);    \
          break;                                                     \
      }                                                              \
  } while (0)

// Macro to check the cuSPARSE status
#define cusparseCheck(stmt)                                          \
  do {                                                               \
      cusparseStatus_t err = stmt;                                   \
      if (err != CUSPARSE_STATUS_SUCCESS) {                          \
          printf("ERROR. Failed to run cuSPARSE stmt %s\n", #stmt);  \
          break;                                                     \
      }                                                              \
  } while (0)


struct timeval t_start, t_end;
void cputimer_start(){
  gettimeofday(&t_start, 0);
}
void cputimer_stop(const char* info){
  gettimeofday(&t_end, 0);
  double time = (1000000.0*(t_end.tv_sec-t_start.tv_sec) + t_end.tv_usec-t_start.tv_usec);
  printf("Timing - %s. \t\tElasped %.0f microseconds \n", info, time);
}

// Initialize the sparse matrix needed for the heat time step, CSR format is used to store the sparse matrix. The sparse matrix is a tridiagonal matrix with the stencil [1 -2 1] on the diagonal and the two adjacent diagonals. The first and last rows are all zeros, which corresponds to the boundary conditions of the heat equation.
void matrixInit(double* A, int* ArowPtr, int* AcolIndx, int dimX,
    double alpha) {
  // Stencil from the finete difference discretization of the equation
  double stencil[] = { 1, -2, 1 };
  // Variable holding the position to insert a new element
  size_t ptr = 0;
  // Insert a row of zeros at the beginning of the matrix
  ArowPtr[0] = 0;
  ArowPtr[1] = ptr;
  // Fill the non zero entries of the matrix
  for (int i = 1; i < (dimX - 1); ++i) {
    // Insert the elements: A[i][i-1], A[i][i], A[i][i+1]
    for (int k = 0; k < 3; ++k) {
      // Set the value for A[i][i+k-1]
      A[ptr] = stencil[k];
      // Set the column index for A[i][i+k-1]
      AcolIndx[ptr++] = i + k - 1;
    }
    // Set the number of newly added elements
    ArowPtr[i + 1] = ptr;
  }
  // Insert a row of zeros at the end of the matrix
  ArowPtr[dimX] = ptr;
}

int main(int argc, char **argv) {
  int device = 0;            // Device to be used
  int dimX;                  // Dimension of the metal rod
  int nsteps;                // Number of time steps to perform
  double alpha = 0.4;        // Diffusion coefficient
  double* temp;              // Array to store the final time step
  double* A;                 // Sparse matrix A values in the CSR format
  int* ARowPtr;              // Sparse matrix A row pointers in the CSR format
  int* AColIndx;             // Sparse matrix A col values in the CSR format
  int nzv;                   // Number of non zero values in the sparse matrix
  double* tmp;               // Temporal array of dimX for computations
  size_t bufferSize = 0;     // Buffer size needed by some routines
  void* buffer = nullptr;    // Buffer used by some routines in the libraries
  int concurrentAccessQ;     // Check if concurrent access flag is set
  int prefetchMode = 1;      // 0: no prefetch, 1: prefetch A only (template), 2: prefetch all arrays
  double zero = 0;           // Zero constant
  double one = 1;            // One constant
  double norm;               // Variable for norm values
  double error;              // Variable for storing the relative error
  double tempLeft = 200.;    // Left heat source applied to the rod
  double tempRight = 300.;   // Right heat source applied to the rod
  
  // cuBLAS and cuSPARSE handles and descriptors
  cublasHandle_t cublasHandle;      // cuBLAS handle
  cusparseHandle_t cusparseHandle;  // cuSPARSE handle

  // Read the arguments from the command line
  if (argc <= 2) {
    printf("Usage: %s <dimX> <nsteps> [prefetch: 0 none, 1 A only (default), 2 all arrays]\n", argv[0]);
    return 1;
  }
  dimX = atoi(argv[1]);
  nsteps = atoi(argv[2]);
  if (argc > 3) prefetchMode = atoi(argv[3]);

  // Print input arguments
  printf("The X dimension of the grid is %d \n", dimX);
  printf("The number of time steps to perform is %d \n", nsteps);
  printf("Prefetch mode %d (0 none, 1 A only, 2 all arrays)\n", prefetchMode);

  // Get if the cudaDevAttrConcurrentManagedAccess flag is set
  gpuCheck(cudaDeviceGetAttribute(&concurrentAccessQ, cudaDevAttrConcurrentManagedAccess, device));

  // Calculate the number of non zero values in the sparse matrix. This number
  // is known from the structure of the sparse matrix
  nzv = 3 * dimX - 6;

  //@@ Insert the code to allocate the temp, tmp and the sparse matrix
  //@@ arrays using Unified Memory
  cputimer_start();
  // using Unified Memory to allocate the arrays, so that they can be accessed by both the CPU and GPU
  gpuCheck(cudaMallocManaged((void**)&temp, dimX * sizeof(double)));
  gpuCheck(cudaMallocManaged((void**)&tmp, dimX * sizeof(double)));
  gpuCheck(cudaMallocManaged((void**)&A, nzv * sizeof(double)));
  gpuCheck(cudaMallocManaged((void**)&ARowPtr, (dimX + 1) * sizeof(int)));
  gpuCheck(cudaMallocManaged((void**)&AColIndx, nzv * sizeof(int)));
  cputimer_stop("Allocating device memory");

  // Check if concurrentAccessQ is non zero in order to prefetch memory
  if (concurrentAccessQ && prefetchMode >= 1) {
    cputimer_start();
    //@@ Insert code to prefetch A asynchronously to CPU
    gpuCheck(cudaMemPrefetchAsync(A, nzv * sizeof(double), cudaCpuDeviceId, 0));
    cputimer_stop("Prefetching GPU memory to the host");
  }

  // Initialize the sparse matrix
  cputimer_start();
  matrixInit(A, ARowPtr, AColIndx, dimX, alpha);
  cputimer_stop("Initializing the sparse matrix on the host");

  //Initiliaze the boundary conditions for the heat equation
  cputimer_start();
  memset(temp, 0, sizeof(double) * dimX);
  temp[0] = tempLeft;
  temp[dimX - 1] = tempRight;
  cputimer_stop("Initializing memory on the host");

  // Prefetch to avoid page fault
  if (concurrentAccessQ && prefetchMode >= 1) {
    cputimer_start();
    //@@ Insert code to prefetch A asynchronously to the GPU
    gpuCheck(cudaMemPrefetchAsync(A, nzv * sizeof(double), device, 0));
    if (prefetchMode >= 2) {
      // Prefetch the other arrays as well
      gpuCheck(cudaMemPrefetchAsync(ARowPtr, (dimX + 1) * sizeof(int), device, 0));
      gpuCheck(cudaMemPrefetchAsync(AColIndx, nzv * sizeof(int), device, 0));
      gpuCheck(cudaMemPrefetchAsync(temp, dimX * sizeof(double), device, 0));
      gpuCheck(cudaMemPrefetchAsync(tmp, dimX * sizeof(double), device, 0));
    }
    // The prefetch is asynchronous: wait for it so that the timing includes the migration
    gpuCheck(cudaDeviceSynchronize());
    cputimer_stop("Prefetching GPU memory to the device");
  }

  //@@ Insert code to create the cuBLAS handle
  cublasCheck(cublasCreate(&cublasHandle));
  //@@ Insert code to create the cuSPARSE handle
  cusparseCheck(cusparseCreate(&cusparseHandle));
  //@@ Insert code to set the cuBLAS pointer mode to CUBLAS_POINTER_MODE_HOST
  cublasCheck(cublasSetPointerMode(cublasHandle, CUBLAS_POINTER_MODE_HOST));
  // The generic SpMV API describes A and the two vectors with its own descriptors
  cusparseSpMatDescr_t matA;
  cusparseDnVecDescr_t vecTemp, vecTmp;
  cusparseCheck(cusparseCreateCsr(&matA, dimX, dimX, nzv, ARowPtr, AColIndx, A,
                                  CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                  CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
  cusparseCheck(cusparseCreateDnVec(&vecTemp, dimX, temp, CUDA_R_64F));
  cusparseCheck(cusparseCreateDnVec(&vecTmp, dimX, tmp, CUDA_R_64F));
  //@@ Insert code to call cusparse api to get the buffer size needed by the sparse matrix per
  //@@ vector (SMPV) CSR routine of cuSPARSE
  cusparseCheck(cusparseSpMV_bufferSize(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &one, matA, vecTemp, &zero, vecTmp, CUDA_R_64F,
                                        CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize));


  //@@ Insert code to allocate the buffer needed by cuSPARSE
  gpuCheck(cudaMalloc(&buffer, bufferSize));


  // Timing of the SpMV: CUDA events around each cusparseSpMV call
  cudaEvent_t evStart, evStop;
  gpuCheck(cudaEventCreate(&evStart));
  gpuCheck(cudaEventCreate(&evStop));
  double spmvFirstMs = 0;  // time of the first SpMV call (includes warm-up effects)
  double spmvRestMs = 0;   // summed time of all the other SpMV calls
  int stepsDone = 0;       // number of time steps actually performed

  // Perform the time step iterations
  cputimer_start();
  for (int it = 0; it < nsteps; ++it) {
    //@@ Insert code to call cusparse api to compute the SMPV (sparse matrix multiplication) for
    //@@ the CSR matrix using cuSPARSE. This calculation corresponds to:
    //@@ tmp = A * temp
    gpuCheck(cudaEventRecord(evStart, 0));
    cusparseCheck(cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                               &one, matA, vecTemp, &zero, vecTmp, CUDA_R_64F,
                               CUSPARSE_SPMV_ALG_DEFAULT, buffer));
    gpuCheck(cudaEventRecord(evStop, 0));
    gpuCheck(cudaEventSynchronize(evStop));
    float spmvMs = 0;
    gpuCheck(cudaEventElapsedTime(&spmvMs, evStart, evStop));
    if (it == 0) spmvFirstMs = spmvMs; else spmvRestMs += spmvMs;
    ++stepsDone;

    //@@ Insert code to call cublas api to compute the axpy routine using cuBLAS.
    //@@ This calculation corresponds to: temp = alpha * tmp + temp
    cublasCheck(cublasDaxpy(cublasHandle, dimX, &alpha, tmp, 1, temp, 1));

    //@@ Insert code to call cublas api to compute the norm of the vector using cuBLAS
    //@@ This calculation corresponds to: ||temp||
    cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));  // norm of tmp = A*temp (the stop criterion)

    // If the norm of A*temp is smaller than 10^-4 exit the loop
    if (norm < 1e-4)
      break;
  }
  gpuCheck(cudaDeviceSynchronize());
  cputimer_stop("Time stepping loop");

  // FLOPS of the SpMV: every non zero value takes 1 multiplication + 1 addition
  double flopPerSpMV = 2.0 * nzv;
  printf("SpMV: %.0f FLOP per call, %d time steps performed\n", flopPerSpMV, stepsDone);
  printf("SpMV: first call %.2f us\n", 1000.0 * spmvFirstMs);
  if (stepsDone > 1) {
    double avgUs = 1000.0 * spmvRestMs / (stepsDone - 1);
    printf("SpMV: average of the other %d calls %.2f us -> %.4f GFLOP/s\n",
           stepsDone - 1, avgUs, flopPerSpMV / (avgUs * 1e3));
  }

  // Calculate the exact solution below to compute the relative error of the approximation
  // The exact (steady state) solution is a straight line from tempLeft to tempRight; it overwrites tmp
  thrust::device_ptr<double> thrustPtr(tmp);
  thrust::sequence(thrustPtr, thrustPtr + dimX, tempLeft, (tempRight - tempLeft) / (dimX - 1));

  // Calculate the relative approximation error:
  double minus_one = -1;
  //@@ Insert the code to call cublas api to compute the difference between the exact solution
  //@@ and the approximation
  //@@ This calculation corresponds to: tmp = -temp + tmp
  cublasCheck(cublasDaxpy(cublasHandle, dimX, &minus_one, temp, 1, tmp, 1));

  //@@ Insert the code to call cublas api to compute the norm of the absolute error
  //@@ This calculation corresponds to: || tmp ||
  cublasCheck(cublasDnrm2(cublasHandle, dimX, tmp, 1, &norm));

  error = norm;
  //@@ Insert the code to call cublas api to compute the norm of temp
  //@@ This calculation corresponds to: || temp ||
  cublasCheck(cublasDnrm2(cublasHandle, dimX, temp, 1, &norm));

  // Calculate the relative error
  error = error / norm;
  printf("The relative error of the approximation is %f\n", error);

  gpuCheck(cudaEventDestroy(evStart));
  gpuCheck(cudaEventDestroy(evStop));
  cusparseCheck(cusparseDestroySpMat(matA));
  cusparseCheck(cusparseDestroyDnVec(vecTemp));
  cusparseCheck(cusparseDestroyDnVec(vecTmp));

  //@@ Insert the code to destroy the cuSPARSE handle
  cusparseCheck(cusparseDestroy(cusparseHandle));

  //@@ Insert the code to destroy the cuBLAS handle
  cublasCheck(cublasDestroy(cublasHandle));


  //@@ Deallocate device (Unified Memory) allocations; no host malloc/free needed in this example
  gpuCheck(cudaFree(buffer));
  gpuCheck(cudaFree(temp));
  gpuCheck(cudaFree(tmp));
  gpuCheck(cudaFree(A));
  gpuCheck(cudaFree(ARowPtr));
  gpuCheck(cudaFree(AColIndx));



  return 0;
}
