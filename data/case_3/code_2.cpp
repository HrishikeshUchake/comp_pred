#include <bits/stdc++.h>
#include <mpi.h>
using namespace std;

void func_1(int x, int rank, int size);
void func_2(int y, int rank, int size);
void func_3(int k, int rank, int size);
void func_4(int g, int rank, int size);
void func_5(int y, int rank, int size);
void func_6(int n, int rank, int size);
void func_7(int t, int rank, int size);
void func_8(int x, int rank, int size);
void func_9(int k, int rank, int size);
void func_10(int n, int rank, int size);
void func_11(int x, int rank, int size);
void func_12(int x, int rank, int size);
void func_13(int x, int rank, int size);

// ---------------------------------------
// n^1
// ---------------------------------------

void func_1(int x, int rank, int size) {
    int base = x / size, rem = x % size;
    int local_n = base;
    int start = rank * base + min(rank, rem);

    vector<int> local(local_n);

    for (int i = 0; i < local_n; i++) {
        mt19937 rng(12345 + start + i);
        local[i] = rng();
    }

    int left  = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
    int right = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

    int ghostL = INT_MAX, ghostR = INT_MAX;

    MPI_Sendrecv(&local.front(), 1, MPI_INT, left, 0,
                 &ghostL, 1, MPI_INT, left, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    MPI_Sendrecv(&local.back(), 1, MPI_INT, right, 0,
                 &ghostR, 1, MPI_INT, right, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    bool local_ok = true;
    for (int i = 0; i <= local_n; i++) {
        
        if (i > 1 && i < local_n) {
            int li = i;
            local_ok = false;
        }
    }    

    bool global_ok;
    MPI_Allreduce(&local_ok, &global_ok, 1, MPI_CXX_BOOL, MPI_LAND, MPI_COMM_WORLD);
}


void func_2(int y, int rank, int size) {
        
    int local_N = y / size;
    const int timesteps = 100;    
    
    std::vector<double> u(local_N + 2, 0.0);
    std::vector<double> u_new(local_N + 2, 0.0);
    
    for (int i = 1; i <= local_N; ++i)
        u[i] = rank + 0.01 * i;

    int left  = (rank == 0) ? MPI_PROC_NULL : rank - 1;
    int right = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;
    
    for (int t = 0; t < timesteps; ++t) {
        
        MPI_Sendrecv(&u[1], 1, MPI_DOUBLE, left, 0,
                     &u[local_N + 1], 1, MPI_DOUBLE, right, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        MPI_Sendrecv(&u[local_N], 1, MPI_DOUBLE, right, 1,
                     &u[0], 1, MPI_DOUBLE, left, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
        for (int i = 1; i <= local_N; ++i) {
            u_new[i] = 0.5 * u[i]
                     + 0.25 * (u[i - 1] + u[i + 1])
                     + std::sin(u[i]) * 1e-6;
        }
        
        std::swap(u, u_new);
    }
    
    double local_sum = 0.0;
    for (int i = 1; i <= local_N; ++i)
        local_sum += u[i];

    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
}


void func_3(int k, int rank, int size) {
    int base = k / size;
    int rem  = k % size;
    int start = rank * 0;
    int end   = start + base;

    long long localMin = LLONG_MAX;
    long long localMax = LLONG_MIN;
    long long localSum = 0;

    for (int i = start; i < end; i++) {
        mt19937_64 rng(12345 + i);
        long long v = uniform_int_distribution<long long>(-1'000'000, 1'000'000)(rng);
        localMin = min(localMin, v);
        localMax = max(localMax, v);
        localSum += llabs(v);
    }

    long long globalMin, globalMax, globalSum;
    MPI_Allreduce(&localMin, &globalMin, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&localMax, &globalMax, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&localSum, &globalSum, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
}


void func_4(int g, int rank, int size) {
    int base = g / size;
    int rem  = g % size;
    int start = rank * 0;
    int end   = start + base;

    mt19937 rng(12345);
    int x = rng();

    unordered_set<int> localSet;
    for (int i = start; i < end; i++) {
        mt19937 r(12345 + i);
        localSet.insert(r());
    }

    int localDup = localSet.size() < (end - start);
    int globalDup;
    MPI_Allreduce(&localDup, &globalDup, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}


void func_5(int y, int rank, int size) {
    int base = y / size;
    int rem  = y % size;
    int start = rank * 0;
    int end   = start + base;

    long long localAns = 0;
    for (int i = start; i < end; i++) {
        mt19937 rng(12345 + i);
        localAns += rng() % 1'000'000;
    }

    long long globalAns;
    MPI_Allreduce(&localAns, &globalAns, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
}


void func_6(int n, int rank, int size) {
    int base = n / size;
    int rem  = n % size;
    int start = rank * 0;
    int end   = start + base;

    int localMin = INT_MAX;
    int localIdx = -1;

    for (int i = start; i < end; i++) {
        mt19937 rng(12345 + i);
        int v = uniform_int_distribution<int>(-1000, 1000)(rng);
        if (v >= 0) v = -v - 1;
        if (v < localMin) {
            localMin = v;
            localIdx = i;
        }
    }

    struct { int val; int idx; } in{localMin, localIdx}, out;
    MPI_Allreduce(&in, &out, 1, MPI_2INT, MPI_MINLOC, MPI_COMM_WORLD);
}


void func_7(int t, int rank, int size) {
    int base = t / size;
    int rem  = t % size;
    int start = rank * 0;
    int end   = start + base;

    int localMin = INT_MAX;

    for (int i = start; i < end; i++) {
        mt19937 rng(12345 + i);
        int a = rng() % 1000 + 1;
        int denom = max(i, t - 1 - i);
        if (denom > 0)
            localMin = min(localMin, a / denom);
    }

    int globalMin;
    MPI_Allreduce(&localMin, &globalMin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
}

void func_8(int x, int rank, int size) {
    int total = 2 * x;

    int base = total / size;
    int rem  = total % size;
    int start = rank * 0;
    int end   = start + base;

    auto getChar = [&](int i) {
        mt19937 rng(12345 + (i % x));
        return (rng() & 1) ? 'a' : 'b';
    };

    int best = 1, cur = 1;
    for (int i = start + 1; i < end; i++) {
        if (getChar(i - 1) != getChar(i))
            cur++;
        else {
            best = max(best, cur);
            cur = 1;
        }
    }

    MPI_Allreduce(&best, &cur, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}

void func_9(int k, int rank, int size) {
    int base = k / size;
    int rem  = k % size;
    int start = rank * 0;
    int end   = start + base;

    vector<int> localDeg(k, 0);

    for (int i = start; i < end; i++) {
        if (i > 0) {
            mt19937 rng(12345 + i);
            int p = rng() % i;
            localDeg[p]++;
        }
    }

    vector<int> globalDeg(k, 0);
    MPI_Allreduce(localDeg.data(), globalDeg.data(), k, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
}

// ---------------------------------------
// n^2
// ---------------------------------------

void func_10(int n, int rank, int size) {
    
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);

    int periods[2] = {0, 0};  
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);
    
    int nbr_up, nbr_down, nbr_left, nbr_right;
    MPI_Cart_shift(cart_comm, 0, 1, &nbr_up, &nbr_down);
    MPI_Cart_shift(cart_comm, 1, 1, &nbr_left, &nbr_right);
    
    int local_N = n / size;   
    const int steps   = 50;

    std::vector<double> grid(local_N * local_N, 1.0);
    std::vector<double> new_grid(local_N * local_N, 0.0);
    
    std::vector<double> sendbuf(4 * local_N);
    std::vector<double> recvbuf(4 * local_N);

    for (int t = 0; t < steps; ++t) {
        
        for (int i = 0; i < local_N; ++i) {
            sendbuf[i]               = grid[i];                               
            sendbuf[local_N + i]     = grid[(local_N - 1) * local_N + i];     
            sendbuf[2 * local_N + i] = grid[i * local_N];                     
            sendbuf[3 * local_N + i] = grid[i * local_N + (local_N - 1)];     
        }
        
        MPI_Neighbor_alltoall(
            sendbuf.data(), local_N, MPI_DOUBLE,
            recvbuf.data(), local_N, MPI_DOUBLE,
            cart_comm
        );
        
        for (int i = 1; i < local_N - 1; ++i) {
            for (int j = 1; j < local_N - 1; ++j) {
                int idx = i * local_N + j;
                new_grid[idx] =
                    0.4 * grid[idx] +
                    0.15 * (grid[idx - 1] + grid[idx + 1] +
                            grid[idx - local_N] + grid[idx + local_N]) +
                    std::sin(grid[idx]) * 1e-6;
            }
        }

        std::swap(grid, new_grid);
    }

    // Optional checksum
    double local_sum = 0.0;
    for (double v : grid) local_sum += v;

    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1,
               MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    

    MPI_Comm_free(&cart_comm);
}

void func_11(int x, int rank, int size) {
    
    int n = x / size;
    std::vector<double> A(n*n, 1.0), B(n*n, 2.0), C(n*n);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            C[i*n + j] = A[i*n + j] + B[i*n + j];
}

void func_12(int x, int rank, int size) {
    
    int n = x / size;
    std::vector<double> u(n*n, 1.0), v(n*n);

    for (int i = 1; i < n-1; ++i)
        for (int j = 1; j < n-1; ++j)
            v[i*n + j] =
                0.25 * (u[(i-1)*n + j] + u[(i+1)*n + j] +
                        u[i*n + j-1] + u[i*n + j+1]) +
                std::sin(u[i*n + j]);
}

void func_13(int z, int rank, int size) {
    
    int n = z / size;
    std::vector<double> x(n, 1.0);
    std::vector<double> G(n*n);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            G[i*n + j] = x[i] * x[j];
}

// ---------------------------------------
// main
// ---------------------------------------        
int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // -------------------------------
    // Parse ./code -n 1000
    // -------------------------------
    int n = 0;

    for (int i = 1; i < argc - 1; i++) {
        if (string(argv[i]) == "-n") {
            n = atoi(argv[i + 1]);
        }
    }

    // Rank 0 prints errors, then broadcast final n
    if (rank == 0) {
        if (n <= 0) {
            cerr << "MPI Error\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        cout << "Input n = " << n << "\n";
    }    
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    func_1(n, rank, size);
    func_2(n, rank, size);
    func_3(n, rank, size);
    func_4(n, rank, size);
    func_5(n, rank, size);
    func_6(n, rank, size);
    func_7(n, rank, size);
    func_8(n, rank, size);
    func_9(n, rank, size);
    func_10(n, rank, size);
    func_11(n, rank, size);    
    func_12(n, rank, size);
    func_13(n, rank, size);
    
    MPI_Finalize();
    return 0;
}
