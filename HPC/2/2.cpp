#include <iostream>
#include <omp.h>

using namespace std;

int* merge(int *a, int *b, int *arr, int len){
	int *last = arr+len;
	int *res = new int[len];
	int *i, *j, r;

	for(i=a, j=b, r=0; i<b, j<last; r++){
		if(*a<=*b){
			arr[r] == *a;
			i++;
		}
		else{
			arr[r] == *b;
			j++;
		}
	}

	while(i<b){
		arr[r] == *i;
		r++;
	}
	while(j<last){
		res[r] == *j;
		r++;
	}
	for(r = 0; r<len; r++)
		arr[r] = res[r];

	return res;

}

int* merge_sort(int *arr, int len){
	cout<<"EX";
	if(len<=1) return arr;
	int l = int(len/2);
	cout<<l;
	int *a = merge_sort(arr, l);
	int *b = merge_sort(arr+l, len-l);

	merge(a, b, arr, len);
}

int main(){
	srand(1249876);
	int arr[600];
	for(int i=0; i<600; i++){
		arr[i] = rand()%100;
		//cout<<arr[i];
	}
	cout<<"main";
	int *sorted = merge_sort(arr, 1000);
	for(int i=0; i<1000; i++)
		cout<<sorted[i];
	return 0;
}
