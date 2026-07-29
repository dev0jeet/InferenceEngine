Tensor::Tensor(int r,int c)
{ 
	rows=r;
	cols=c;

	cudaMalloc(&d_data,rows*cols*sizeof(float));
}

Tensor::~Tensor()
{
	cudaFree(d_data);
}
