#include <mpi.h>
#include <iostream>
#include <vector>
#include <random>

using namespace std;

long long foldLocalArray(vector<long long>& arr) {
    int activeLength = arr.size();
    while (activeLength > 1) {
        int numTasks = activeLength / 2;
        for (int i = 0; i < numTasks; i++) {
            int rightIndex = activeLength - 1 - i;
            arr[i] = arr[i] + arr[rightIndex];
        }
        activeLength = (activeLength + 1) / 2;
    }
    return arr.empty() ? 0 : arr[0];
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Status status;

    const int N = 50'000'000;
    
    int padding = (size - (N % size)) % size;
    int adjusted_N = N + padding;
    int local_n = adjusted_N / size;

    vector<long long> local_arr(local_n);
    vector<long long> global_arr;

    if (rank == 0) {
        global_arr.resize(adjusted_N, 0); 
        mt19937 gen(random_device{}());
        uniform_int_distribution<> dis(1, 10);
        
        for (int i = 0; i < N; ++i) {
            global_arr[i] = dis(gen);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    MPI_Scatter(global_arr.data(), local_n, MPI_LONG_LONG,
                local_arr.data(), local_n, MPI_LONG_LONG,
                0, MPI_COMM_WORLD);

    long long current_val = foldLocalArray(local_arr);
    
    int active_ranks = size;

    while (active_ranks > 1) {
        int half = active_ranks / 2;

        if (rank < half) {
            int source_rank = active_ranks - 1 - rank;
            long long received_val;
            
            MPI_Recv(&received_val, 1, MPI_LONG_LONG, source_rank, 0, MPI_COMM_WORLD, &status);
            current_val += received_val;
        } 
        else if (rank >= half && rank < active_ranks) {
            int dest_rank = active_ranks - 1 - rank;
            MPI_Send(&current_val, 1, MPI_LONG_LONG, dest_rank, 0, MPI_COMM_WORLD);
        }
        
        active_ranks = (active_ranks + 1) / 2;
        MPI_Barrier(MPI_COMM_WORLD);
    }

    double end_time = MPI_Wtime();

    if (rank == 0) {
        cout << "Total Sum: " << current_val << endl;
        cout << "Execution time: " << (end_time - start_time) << " seconds." << endl;
    }

    MPI_Finalize();
    return 0;
}