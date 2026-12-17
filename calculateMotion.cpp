#include <vector>
#include <cmath>
#include <omp.h>

using namespace std;

const double G = 1.0;
const double EPS = 1e-12;

struct Particle {
    double x, y;
    double vx, vy;
    double m;
};

vector<Particle> calculateMotion(const vector<Particle>& particles, int steps, double dt, int num_threads, omp_sched_t schedule) {
    omp_set_num_threads(num_threads);
    omp_set_schedule(schedule, 0);
    const int n = static_cast<int>(particles.size());

    vector<Particle> current = particles;
    vector<double> ax(n), ay(n);

    for (int step = 0; step < steps; step++) {

        #pragma omp parallel for schedule(runtime)
        for (int i = 0; i < n; i++) {
            double fx = 0.0;
            double fy = 0.0;

            for (int j = 0; j < n; j++) {
                if (i == j) continue;

                double dx = current[j].x - current[i].x;
                double dy = current[j].y - current[i].y;

                double r2 = dx * dx + dy * dy + EPS * EPS;
                double r3 = r2 * sqrt(r2);

                double factor = G * current[j].m / r3;

                fx += factor * dx;
                fy += factor * dy;
            }

            ax[i] = fx;
            ay[i] = fy;
        }

        #pragma omp parallel for schedule(runtime)
        for (int i = 0; i < n; i++) {
            current[i].vx += ax[i] * dt;
            current[i].vy += ay[i] * dt;

            current[i].x += current[i].vx * dt;
            current[i].y += current[i].vy * dt;
        }
    }
    return current;
}
