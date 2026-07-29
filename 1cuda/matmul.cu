#include<iostream>
#include<cuda_runtime.h>

__global__ 
void matrix_multiply(const float* A,const float* B,float* C,int M,int K,int N){
   int row = blockIdx.y*blockDim.y + threadIdx.y;
   int col = blockIdx.x*blockDim.x + threadIdx.x;
   
   if(row < M && col < N){
   float sum =0.0f;

   for(int k=0;k<K;k++){
   sum+=A[row*K+k]*B[k*N+col];
   }
   C[row*N+col]=sum;
   }
}

int main(){
	int M=2,K=3,N=2;
	float h_A[]={1,2,3,4,5,6};
	float h_B[]={7,8,9,10,11,12};
	float h_C[M*N];
	float* d_A;
	float* d_B;
	float* d_C;

	cudaMalloc(&d_A,M*K*sizeof(float));
        cudaMalloc(&d_B,K*N*sizeof(float));
        cudaMalloc(&d_C,M*N*sizeof(float));
	
	cudaMemcpy(d_A,h_A,M*K*sizeof(float),cudaMemcpyHostToDevice);
	cudaMemcpy(d_B,h_B,K*N*sizeof(float),cudaMemcpyHostToDevice);

	dim3 threads_per_block(16,16);
	dim3 number_of_blocks((N+15)/16,(M+15)/16);

   	matrix_multiply<<<number_of_blocks,threads_per_block>>>(d_A,d_B,d_C,M,K,N);

	cudaMemcpy(h_C,d_C,M*N*sizeof(float),cudaMemcpyDeviceToHost);
	std::cout<<"REsult:\n";
	for(int i=0;i<M;i++){
		for(int j=0;j<N;j++){
			std::cout<<h_C[i*N+j]<<" ";}
		std::cout<<"\n";
	}

	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);
	return 0;
}
