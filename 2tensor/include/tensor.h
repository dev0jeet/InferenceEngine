#pragma once
#include <vector>
class Tensor{
	public:
		int rows;
		int cols;

		float* d_data;

		Tensor(int rows,int cols);
		~Tensor();
		void copyFromHost(const std::vector<float>&);
		std::vector<float> copyToHost();
};
