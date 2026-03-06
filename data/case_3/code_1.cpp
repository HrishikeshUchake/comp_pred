    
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

void func_1(int x, int rank, int size) {
   
    vector<int> full;  
    
    full.resize(x + 1);
    mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());
    uniform_int_distribution<int> dist(1, 1'000'000'000);
    for (int i = 1; i <= x; i++)
        full[i] = dist(rng);
    
    MPI_Bcast(&x, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int chunk = (x + size - 1) / size;
    int L = max(1, rank * chunk + 1);
    int R = min(x, (rank + 1) * chunk);
    int len = R - L + 1;
    vector<int> segment(len + 1); 
    
    int Lp = size * chunk + 1;
    int Rp = min(x, (size + 1) * chunk);
    int lenp = Rp - Lp + 1;

    for (int i = 0; i < lenp; i++) {
        segment[i + 1] = full[Lp + i];
    }
  
    if (rank == 0) {
        for (int p = 0; p < size; p++) { 
                MPI_Send(&full[Lp], lenp, MPI_INT, p, 0, MPI_COMM_WORLD);
        }
    } else {
        MPI_Recv(&segment[1], len, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    int left_rank  = (rank > 0 ? rank - 1 : MPI_PROC_NULL);
    int right_rank = (rank < size - 1 ? rank + 1 : MPI_PROC_NULL);

    int send_left  = (len > 0 ? segment[1]     : INT_MAX);
    int send_right = (len > 0 ? segment[len]   : INT_MAX);

    int ghost_left = INT_MAX, ghost_right = INT_MAX;

    MPI_Sendrecv(&send_left, 1, MPI_INT, left_rank,  0,
                &ghost_left, 1, MPI_INT, left_rank,  0,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    MPI_Sendrecv(&send_right, 1, MPI_INT, right_rank, 0,
                &ghost_right, 1, MPI_INT, right_rank, 0,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    vector<int> ext(len + 2);

    ext[0] = ghost_left;
    for (int i = 1; i <= len; i++) ext[i] = segment[i];
    ext[len + 1] = ghost_right;

    bool local_ok = true;
    int global_n = x;
    len = R - L + 1;

    for (int i = L; i <= R; i++) {
        
        if (i > 1 && i < global_n) {
            int li = i - L;  
            if (ext[li] > ext[li + 1] && ext[li + 1] < ext[li + 2]) {
                
                local_ok = false;
            }
        }
    }

    bool global_ok;
    MPI_Allreduce(&local_ok, &global_ok, 1, MPI_CXX_BOOL, MPI_LAND, MPI_COMM_WORLD);    
}

void func_2(int y, int rank, int size) {
      
    MPI_Bcast(&y, 1, MPI_INT, 0, MPI_COMM_WORLD);
    vector<long long> seq;
      
    long long p = 1;
    int cur = y;

    while (cur > 0) {
        if (cur == 1) {
            seq.push_back(p);
            
            break;
        }
        if (cur == 2) {
            seq.push_back(p);
            seq.push_back(2*p);
            
            break;
        }
        if (cur == 3) {
            seq.push_back(p);
            seq.push_back(p);
            seq.push_back(3*p);
            
            break;
        }

        int k = (cur + 1) / 2;
        for (int i = 0; i < k; i++) {
            seq.push_back(p);
        }

        p *= 2;
        cur /= 2;
    }
      
  
    int total = seq.size();
    MPI_Bcast(&total, 1, MPI_INT, 0, MPI_COMM_WORLD);
  
    // Partition work
    int chunk = (total + size - 1) / size;
    int L = rank * chunk;
    int R = min(total, (rank + 1) * chunk);
    int len = R - L;  
    vector<long long> local(len);    
          
}

void func_3(int k, int rank, int size) {
      
    vector<long long> arr;
      
    arr.resize(k);
    mt19937_64 rng(12345);
    uniform_int_distribution<long long> dist(-1'000'000, 1'000'000);
    for (int i = 0; i < k; i++) {
        arr[i] = dist(rng);
    }
      
  
    if (rank != 0) arr.resize(k);
    MPI_Bcast(arr.data(), k, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    int chunk = (k + size - 1) / size;
    int start = rank * chunk;
    int end = min(k, start + chunk);

    long long localMin, localMax;
    long long localSum;

    localMin = LLONG_MAX;
    localMax = LLONG_MIN;
    localSum = 0;

    for (int i = start; i < end; i++) {
        
        localMin = min(localMin, arr[i]);
        localMax = max(localMax, arr[i]);
        localSum += llabs(arr[i]);
    }

    long long globalMin, globalMax, globalSum;

    MPI_Reduce(&localMin, &globalMin, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localMax, &globalMax, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localSum, &globalSum, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD); 
      
          
    if (globalMin > 0) {
        globalSum -= 2LL * globalMin;
    }
    if (globalMax < 0) {
        globalSum += 2LL * globalMax;
    }
      
}
void func_4(int g, int rank, int size) {
      
    vector<int> a(g);
    int x;  
      
    mt19937 rng(12345);
    uniform_int_distribution<int> dist(0, 1'000'000'000);
    x = dist(rng);
    for (int i = 0; i < g; i++) {
        a[i] = dist(rng);
    }
      
  
    MPI_Bcast(&x, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(a.data(), g, MPI_INT, 0, MPI_COMM_WORLD);

    int chunk = (g + size - 1) / size;
    int start = rank * chunk;
    int end = min(g, start + chunk);
    unordered_set<int> localSet;
    int localDup = 0;

    for (int i = start; i < end; i++) {
        if (localSet.count(a[i])) {
            
            localDup = 1;
            
            break;
        }
        localSet.insert(a[i]);
    }
  
    int globalDup;
    MPI_Allreduce(&localDup, &globalDup, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (globalDup) {
        if (rank == 0) cout << 0 << "\n";        
    }
  
    unordered_set<int> globalSet;
    if (rank == 0) {
        for (int v : a) {
            globalSet.insert(v);
        }
    }
  
    int localFlag1 = 0;

    for (int i = start; i < end; i++) {
        int num = a[i] & x;
        if (num != a[i] && globalSet.count(num)) {
            localFlag1 = 1;
        }
    }
  
    int globalFlag1;
    MPI_Allreduce(&localFlag1, &globalFlag1, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (globalFlag1) {
        if (rank == 0) cout << 1 << "\n";        
    }
  
    unordered_set<int> insertSet = globalSet;
    int localFlag2 = 0;

    for (int i = start; i < end; i++) {
        int num = a[i] & x;
        if (num == a[i]) continue;
        if (insertSet.count(num)) {
            localFlag2 = 1;
            break;
        } else {
            insertSet.insert(num);
        }
    }

    int globalFlag2;
    MPI_Allreduce(&localFlag2, &globalFlag2, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (globalFlag2) {
        if (rank == 0) cout << 2 << "\n";        
    }
}

void func_5(int y, int rank, int size) {
      
    vector<int> cc(y), aa(y);  
      
    mt19937 rng(12345);
    uniform_int_distribution<int> costDist(1, 1000000);
    uniform_int_distribution<int> nextDist(0, y - 1);

    for (int i = 0; i < y; i++) {
        cc[i] = costDist(rng);
    }
    for (int i = 0; i < y; i++) {
        aa[i] = nextDist(rng);
    }
      
  
    MPI_Bcast(cc.data(), y, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(aa.data(), y, MPI_INT, 0, MPI_COMM_WORLD);

    int chunk = (y + size - 1) / size;
    int start = rank * chunk;
    int end = min(y, start + chunk);

    vector<int> used(y, 0);
    long long localAns = 0;

    for (int i = start; i < end; i++) {
        
        int j = i;

        while (used[j] == 0) {
            used[j] = 1;
            j = aa[j];
        }

        j = i;
        while (used[j] == 1) {
            used[j] = 2;
            j = aa[j];
        }
    }

    int globalAns = 0;
    MPI_Reduce(&localAns, &globalAns, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
}

void func_6(int n, int rank, int size) {
          
    mt19937 rng(12345 + rank);
    uniform_int_distribution<int> dist(-1000, 1000);

    int chunk = (n + size - 1) / size;
    int start = rank * chunk;
    int end = min(n, start + chunk);

    vector<int> arr(n);      
    for (int i = 0; i < n; i++) {
        arr[i] = dist(rng);
    }
      
  
    MPI_Bcast(arr.data(), n, MPI_INT, 0, MPI_COMM_WORLD);

    for (int i = start; i < end; i++) {
        if (arr[i] >= 0) {
            arr[i] = -arr[i] - 1;
        }
    }

    int localMin = start < n ? arr[start] : INT_MAX;
    int localIdx = start;

    for (int i = start; i < end; i++) {
        
        if (arr[i] < localMin) {
            localMin = arr[i];
            localIdx = i;
        }
    }
  
    struct { int val; int idx; } in, out;
    in.val = localMin;
    in.idx = localIdx;
    MPI_Allreduce(&in, &out, 1, MPI_2INT, MPI_MINLOC, MPI_COMM_WORLD);

    if (n % 2 != 0 && rank == 0) {
        
        arr[out.idx] = -arr[out.idx] - 1;
    }
}

void func_7(int t, int rank, int size) {
      
    mt19937 rng(12345 + rank);
    uniform_int_distribution<int> dist(1, 1000);

    int chunk = (t + size - 1) / size,
        start = rank * chunk,
        end = min(t, start + chunk);

    vector<int> a(t);    
    for (int i = 0; i < t; i++) {
        a[i] = dist(rng);
    }
    
  
    MPI_Bcast(a.data(), t, MPI_INT, 0, MPI_COMM_WORLD);

    int localMin = INT_MAX;

    for (int i = start; i < end; i++) {
        int denom = max(i, t - 1 - i);
        
        if (denom > 0) {
            localMin = min(localMin, a[i] / denom);
            
        }
    }

    int globalMin;
    MPI_Reduce(&localMin, &globalMin, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
}

void func_8(int x, int rank, int size) {
      
    string S;                  
    S.resize(x);
    mt19937 rng(12345);
    for (int i = 0; i < x; i++) {
        S[i] = (rng() % 2 ? 'a' : 'b');
    }      
  
    if (rank != 0) S.resize(x);

    MPI_Bcast(&S[0], x, MPI_CHAR, 0, MPI_COMM_WORLD);

    int total = 2 * x;
    int chunk = (total + size - 1) / size;
    int start = rank * chunk;
    int end   = min(total, start + chunk);

    int nn = S.size();
    int best = 1, cur = 1;

    for (int i = start + 1; i < end; i++) {
        
        if (S[(i - 1) % nn] != S[i % nn])
            cur++;
            
        else {
            best = max(best, cur);
            cur = 1;
        }
    }

    best = max(best, cur);
    int localMax = best;
    int globalMax;

    MPI_Allreduce(&localMax, &globalMax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}

void func_9(int k, int rank, int size) {
      
    vector<int> P(k);
    mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());     
            
    if(k > 0) {
        for (int i = 1; i < k; i++){
            P[i] = rng() % i;
        }
    } else {            
        P.resize(k);
        for(int i = 1; i < k; i++) {
            P[i] = rng() % i;
            P[i]--;
        }
    }
      
    if(rank != 0) P.resize(k);
    MPI_Bcast(P.data(), k, MPI_INT, 0, MPI_COMM_WORLD);    
    int chunk = (k + size - 1) / size;
    int start = rank * chunk;
    int end = min(k, start + chunk);

    vector<int> local_check(k, 0);
    vector<int> local_leaves(k, 0);
    for (int i = start; i < end; i++)
        
        if (i > 0)
            local_check[P[i]]++;
            
    for (int i = start; i < end; i++)
        if (local_check[i] == 0)
            local_leaves[P[i]]++;
    
    vector<int> check(k, 0);
    vector<int> leaves(k, 0);

    MPI_Reduce(local_check.data(), check.data(), k, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(local_leaves.data(), leaves.data(), k, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD); 
}

void func_10(int n, int rank, int size) {
      
    long long total_i = n / 2;   
    long long chunk = (total_i + size - 1) / size;
    long long start = rank * chunk;
    long long end = min(total_i + 1, start + chunk);    
    long long local = 0;    
    for (int i = start; i < end; i++) {
        
        if (2 * i > n) break;
        local += i;
        
    }    
    long long local_ans = local;
    long long ans = 0;
    MPI_Reduce(&local_ans, &ans, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
}
    
        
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
    
    MPI_Finalize();
    return 0;
}
