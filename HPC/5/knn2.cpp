#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <map>
#include <omp.h>

// Represents a single labeled data point
struct Point {
    std::vector<double> features;
    int label;
};

// Euclidean distance calculation: sqrt(sum((a_i - b_i)^2))
double calculateDistance(const Point& p1, const Point& p2) {
    double sum = 0.0;
	#pragma omp parallel for
    for (size_t i = 0; i < p1.features.size(); ++i) {
        sum += std::pow(p1.features[i] - p2.features[i], 2);
    }
    return std::sqrt(sum);
}

// KNN Classification Function
int knnClassify(const std::vector<Point>& dataset, const Point& query, int k) {
    // 1. Calculate distance from query to every point in the dataset
    std::vector<std::pair<double, int>> distances;
	#pragma omp for
    for (const auto& dataPoint : dataset) {
        double dist = calculateDistance(dataPoint, query);
        distances.push_back({dist, dataPoint.label});
    }

    // 2. Sort distances (ascending order)
    std::sort(distances.begin(), distances.end());

    // 3. Collect the top K neighbors and count votes
    std::map<int, int> votes;
	#pragma omp for
    for (int i = 0; i < k; ++i) {
        votes[distances[i].second]++;
    }

    // 4. Find the label with the majority vote
    int maxVotes = -1;
    int bestLabel = -1;
    for (auto const& [label, count] : votes) {
        if (count > maxVotes) {
            maxVotes = count;
            bestLabel = label;
        }
    }

    return bestLabel;
}

int main() {
    // Simple 2D training dataset (Features: X, Y | Label: 0 or 1)
std::vector<Point> dataset = {
    // Class 0 - clustered around (1.0, 1.0)
    {{1.2, 1.1}, 0}, {{0.8, 0.9}, 0}, {{1.1, 1.3}, 0}, {{0.9, 1.0}, 0}, {{1.3, 1.2}, 0},
    {{1.0, 0.8}, 0}, {{0.7, 1.1}, 0}, {{1.4, 1.0}, 0}, {{1.1, 1.5}, 0}, {{0.9, 0.7}, 0},
    {{1.2, 0.9}, 0}, {{0.8, 1.2}, 0}, {{1.0, 1.1}, 0}, {{1.3, 0.8}, 0}, {{0.9, 1.3}, 0},
    {{1.1, 0.9}, 0}, {{1.4, 1.1}, 0}, {{0.7, 1.0}, 0}, {{1.2, 1.4}, 0}, {{1.0, 1.2}, 0},
    
    // Class 1 - clustered around (5.0, 1.0)
    {{5.2, 1.1}, 1}, {{4.8, 0.9}, 1}, {{5.1, 1.3}, 1}, {{4.9, 1.0}, 1}, {{5.3, 1.2}, 1},
    {{5.0, 0.8}, 1}, {{4.7, 1.1}, 1}, {{5.4, 1.0}, 1}, {{5.1, 1.5}, 1}, {{4.9, 0.7}, 1},
    {{5.2, 0.9}, 1}, {{4.8, 1.2}, 1}, {{5.0, 1.1}, 1}, {{5.3, 0.8}, 1}, {{4.9, 1.3}, 1},
    {{5.1, 0.9}, 1}, {{5.4, 1.1}, 1}, {{4.7, 1.0}, 1}, {{5.2, 1.4}, 1}, {{5.0, 1.2}, 1},
    
    // Class 2 - clustered around (9.0, 1.0)
    {{9.2, 1.1}, 2}, {{8.8, 0.9}, 2}, {{9.1, 1.3}, 2}, {{8.9, 1.0}, 2}, {{9.3, 1.2}, 2},
    {{9.0, 0.8}, 2}, {{8.7, 1.1}, 2}, {{9.4, 1.0}, 2}, {{9.1, 1.5}, 2}, {{8.9, 0.7}, 2},
    {{9.2, 0.9}, 2}, {{8.8, 1.2}, 2}, {{9.0, 1.1}, 2}, {{9.3, 0.8}, 2}, {{8.9, 1.3}, 2},
    {{9.1, 0.9}, 2}, {{9.4, 1.1}, 2}, {{8.7, 1.0}, 2}, {{9.2, 1.4}, 2}, {{9.0, 1.2}, 2},
    
    // Class 3 - clustered around (1.0, 5.0)
    {{1.2, 5.1}, 3}, {{0.8, 4.9}, 3}, {{1.1, 5.3}, 3}, {{0.9, 5.0}, 3}, {{1.3, 5.2}, 3},
    {{1.0, 4.8}, 3}, {{0.7, 5.1}, 3}, {{1.4, 5.0}, 3}, {{1.1, 5.5}, 3}, {{0.9, 4.7}, 3},
    {{1.2, 4.9}, 3}, {{0.8, 5.2}, 3}, {{1.0, 5.1}, 3}, {{1.3, 4.8}, 3}, {{0.9, 5.3}, 3},
    {{1.1, 4.9}, 3}, {{1.4, 5.1}, 3}, {{0.7, 5.0}, 3}, {{1.2, 5.4}, 3}, {{1.0, 5.2}, 3},
    
    // Class 4 - clustered around (5.0, 5.0)
    {{5.2, 5.1}, 4}, {{4.8, 4.9}, 4}, {{5.1, 5.3}, 4}, {{4.9, 5.0}, 4}, {{5.3, 5.2}, 4},
    {{5.0, 4.8}, 4}, {{4.7, 5.1}, 4}, {{5.4, 5.0}, 4}, {{5.1, 5.5}, 4}, {{4.9, 4.7}, 4},
    {{5.2, 4.9}, 4}, {{4.8, 5.2}, 4}, {{5.0, 5.1}, 4}, {{5.3, 4.8}, 4}, {{4.9, 5.3}, 4},
    {{5.1, 4.9}, 4}, {{5.4, 5.1}, 4}, {{4.7, 5.0}, 4}, {{5.2, 5.4}, 4}, {{5.0, 5.2}, 4},
    
    // Class 5 - clustered around (9.0, 5.0)
    {{9.2, 5.1}, 5}, {{8.8, 4.9}, 5}, {{9.1, 5.3}, 5}, {{8.9, 5.0}, 5}, {{9.3, 5.2}, 5},
    {{9.0, 4.8}, 5}, {{8.7, 5.1}, 5}, {{9.4, 5.0}, 5}, {{9.1, 5.5}, 5}, {{8.9, 4.7}, 5},
    {{9.2, 4.9}, 5}, {{8.8, 5.2}, 5}, {{9.0, 5.1}, 5}, {{9.3, 4.8}, 5}, {{8.9, 5.3}, 5},
    {{9.1, 4.9}, 5}, {{9.4, 5.1}, 5}, {{8.7, 5.0}, 5}, {{9.2, 5.4}, 5}, {{9.0, 5.2}, 5},
    
    // Class 6 - clustered around (1.0, 9.0)
    {{1.2, 9.1}, 6}, {{0.8, 8.9}, 6}, {{1.1, 9.3}, 6}, {{0.9, 9.0}, 6}, {{1.3, 9.2}, 6},
    {{1.0, 8.8}, 6}, {{0.7, 9.1}, 6}, {{1.4, 9.0}, 6}, {{1.1, 9.5}, 6}, {{0.9, 8.7}, 6},
    {{1.2, 8.9}, 6}, {{0.8, 9.2}, 6}, {{1.0, 9.1}, 6}, {{1.3, 8.8}, 6}, {{0.9, 9.3}, 6},
    {{1.1, 8.9}, 6}, {{1.4, 9.1}, 6}, {{0.7, 9.0}, 6}, {{1.2, 9.4}, 6}, {{1.0, 9.2}, 6},
    
    // Class 7 - clustered around (5.0, 9.0)
    {{5.2, 9.1}, 7}, {{4.8, 8.9}, 7}, {{5.1, 9.3}, 7}, {{4.9, 9.0}, 7}, {{5.3, 9.2}, 7},
    {{5.0, 8.8}, 7}, {{4.7, 9.1}, 7}, {{5.4, 9.0}, 7}, {{5.1, 9.5}, 7}, {{4.9, 8.7}, 7},
    {{5.2, 8.9}, 7}, {{4.8, 9.2}, 7}, {{5.0, 9.1}, 7}, {{5.3, 8.8}, 7}, {{4.9, 9.3}, 7},
    {{5.1, 8.9}, 7}, {{5.4, 9.1}, 7}, {{4.7, 9.0}, 7}, {{5.2, 9.4}, 7}, {{5.0, 9.2}, 7},
    
    // Class 8 - clustered around (9.0, 9.0)
    {{9.2, 9.1}, 8}, {{8.8, 8.9}, 8}, {{9.1, 9.3}, 8}, {{8.9, 9.0}, 8}, {{9.3, 9.2}, 8},
    {{9.0, 8.8}, 8}, {{8.7, 9.1}, 8}, {{9.4, 9.0}, 8}, {{9.1, 9.5}, 8}, {{8.9, 8.7}, 8},
    {{9.2, 8.9}, 8}, {{8.8, 9.2}, 8}, {{9.0, 9.1}, 8}, {{9.3, 8.8}, 8}, {{8.9, 9.3}, 8},
    {{9.1, 8.9}, 8}, {{9.4, 9.1}, 8}, {{8.7, 9.0}, 8}, {{9.2, 9.4}, 8}, {{9.0, 9.2}, 8},
    
    // Class 9 - clustered around (13.0, 5.0)
    {{13.2, 5.1}, 9}, {{12.8, 4.9}, 9}, {{13.1, 5.3}, 9}, {{12.9, 5.0}, 9}, {{13.3, 5.2}, 9},
    {{13.0, 4.8}, 9}, {{12.7, 5.1}, 9}, {{13.4, 5.0}, 9}, {{13.1, 5.5}, 9}, {{12.9, 4.7}, 9},
    {{13.2, 4.9}, 9}, {{12.8, 5.2}, 9}, {{13.0, 5.1}, 9}, {{13.3, 4.8}, 9}, {{12.9, 5.3}, 9},
    {{13.1, 4.9}, 9}, {{13.4, 5.1}, 9}, {{12.7, 5.0}, 9}, {{13.2, 5.4}, 9}, {{13.0, 5.2}, 9}
};
    int k = 3;
	double x, y;
	std::cout<<"Enter query point:\n > x: "; std::cin>>x;
	std::cout<<" > y: "; std::cin>>y;
	
    Point query = {{x, y}, -1}; // Point we want to classify
	int result;

	auto start = omp_get_wtime();
	for(int i = 0; i<500; i++)
    	result = knnClassify(dataset, query, k);
	auto end = omp_get_wtime();
    std::cout << "Predicted label for the query point: " << result << std::endl;
	std::cout<<"Duration: "<<end-start;
    return 0;
}

