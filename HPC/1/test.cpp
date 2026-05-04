#include <omp.h>
#include <iostream>
#include <chrono>
#include <fstream>
#include <vector>

using namespace std;

int main(){
	ifstream adj("adj_mat");

	vector<string> adj_file;
	string s;
	
	const auto start{chrono::high_resolution_clock::now()};
	while(getline(adj, s)) adj_file.push_back(s);
	#pragma omp parallel for
	for(auto i = adj_file.begin(); i!=adj_file.end(); i++){
	//	cout<<omp_get_thread_num();
		cout<<*i<<endl;
	}
	const auto end{chrono::high_resolution_clock::now()};

	auto dur = end.time_since_epoch().count() - start.time_since_epoch().count();
	cout<<"Duration: "<<dur<<endl;
	adj.close();
	return 0;
}
