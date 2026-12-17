#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>
#include <chrono>
#include <random>
#include <omp.h>

using namespace std;

struct Particle {
    double x, y;
    double vx, vy;
    double m;
};

vector<Particle> generateParticles(int n) {
    vector<Particle> particles(n);
    mt19937 gen(42);
    uniform_real_distribution<double> pos(-100.0, 100.0);
    uniform_real_distribution<double> vel(-0.1, 0.1);
    uniform_real_distribution<double> mass(0.5, 10.0);

    for (int i = 0; i < n; i++) {
        particles[i].x  = pos(gen);
        particles[i].y  = pos(gen);
        particles[i].vx = vel(gen);
        particles[i].vy = vel(gen);
        particles[i].m  = mass(gen);
    }
    return particles;
}

vector<Particle> calculateMotion(const vector<Particle>& particles, int steps, double dt, int num_threads, omp_sched_t schedule);


int main() {
    int N = 5000;
    int steps = 500;
    double dt = 0.001;

    vector<Particle> particles = generateParticles(N);
    vector<Particle> lastResult;

    for (omp_sched_t schedule : {omp_sched_static, omp_sched_dynamic, omp_sched_guided}) {
        for (int threads : {1, 2, 4, 8, 16}) {
            auto start = chrono::high_resolution_clock::now();

            vector<Particle> result = calculateMotion(particles, steps, dt, threads, schedule);

            auto end = chrono::high_resolution_clock::now();
            double elapsed = chrono::duration<double, milli>(end - start).count();

            cout << "schedule " << schedule << " threads " << threads << "\n";
            cout << "Execution time: " << elapsed << " ms\n";

            lastResult = std::move(result);
        }
    }
    return 0;
}
