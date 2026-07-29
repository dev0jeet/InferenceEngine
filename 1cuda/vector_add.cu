#include<iostream>
#include<cuda_runtime.h>

__global__
void vector_add(const float* a,const float*b,float* c,int n){
            int index = blockIdx.x * blockDim.x + threadIdx.x;
            
            if(index < n){
              c[index] = a[index] + b[index];}}

int main(){
      const int N = 1 << 20;
      const size_t size = N * sizeof(float);
      
      float* h_a = new float[N];
      float* h_b = new float[N];
      float* h_c = new float[N];

      for(int i = 0;i< N;i++){
	      h_a[i] = 1.0f;
	      h_b[i] = 2.0f;}

      float* d_a;
      float* d_b;
      float* d_c;

      cudaMalloc(&d_a,size);
      cudaMalloc(&d_b,size);
      cudaMalloc(&d_c,size);

      cudaMemcpy(d_a,h_a,size,cudaMemcpyHostToDevice);
      cudaMemcpy(d_b,h_b,size,cudaMemcpyHostToDevice);
      
      int threads_per_block = 256;
      int blocks = (N + threads_per_block -1) / threads_per_block;

      vector_add<<<blocks, threads_per_block>>>(
		      d_a,
		      d_b,
		      d_c,
		      N);

      cudaMemcpy(
		    h_c,d_c,size,cudaMemcpyDeviceToHost);

      std::cout << "Result: " << h_c[0] << "\n";
      cudaFree(d_a);
      cudaFree(d_b);
      cudaFree(d_c);

      delete[] h_a;
      delete[] h_b;
      delete[] h_c;
      
      return 0;

}


