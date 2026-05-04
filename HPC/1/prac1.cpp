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
	#pragma omp parallel
	{
		shared(s);
		shared(adj);
		while(getline(adj, s)) adj_file.push_back(s);
	}
	for(auto i = adj_file.begin(); i!=adj_file.end(); i++){
		cout<<*i<<endl;
	}
	const auto end{chrono::high_resolution_clock::now()};

	auto dur = end.time_since_epoch().count() - start.time_since_epoch().count();
	cout<<"Duration: "<<dur<<endl;
	adj.close();
	return 0;
}
