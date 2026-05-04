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
	#pragma omp for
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
        {{1.0, 1.0}, 0}, {{1.5, 2.0}, 0}, {{2.0, 1.0}, 0}, // Class 0
        {{5.0, 5.0}, 1}, {{6.0, 5.5}, 1}, {{5.5, 6.0}, 1}  // Class 1
    };

    int k = 3;
	double x, y;
	std::cout<<"Enter query point:\n > x: "; std::cin>>x;
	std::cout<<" > y: "; std::cin>>y;

    Point query = {{x, y}, -1}; // Point we want to classify
	
	double start = omp_get_wtime();
    int result = knnClassify(dataset, query, k);
	double end = omp_get_wtime();
    std::cout << "Predicted label for the query point: " << result << std::endl;
	std::cout<< "Duration: "<<end-start<<std::endl;
    return 0;
}

