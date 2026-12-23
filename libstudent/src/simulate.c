/**
 * Author: Isabel Rosa, isrosa@mit.edu
 **/

#include <assert.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cilk/cilk.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../common/simulate.h"
#include "../include/misc_utils.h"

// Sweep-and-prune
typedef struct {
  int i;
  double minBound, maxBound;
} sphere_bounds_t;

typedef struct simulator_state {
  simulator_spec_t s_spec;
  sphere_t *spheres;
  // cache gravity times mass and the timestep.
  double *gravity_mass;
  float *positions;
  float time_step;
  unsigned char *row_may_collide;
  sphere_bounds_t *bounds;
  uint64_t *candidate_pairs;
  size_t pair_count, pair_capacity;
} simulator_state_t;

simulator_state_t *init_simulator(const simulator_spec_t *spec) {
  simulator_state_t *state =
      (simulator_state_t *)malloc(sizeof(simulator_state_t));
  state->s_spec = *spec;
  state->spheres = malloc(2 * spec->n_spheres * sizeof(sphere_t));
  assert(state->spheres != NULL);
  memcpy(state->spheres, spec->spheres, sizeof(sphere_t) * spec->n_spheres);
  memcpy(state->spheres + state->s_spec.n_spheres, spec->spheres,
         sizeof(sphere_t) * state->s_spec.n_spheres);
  state->bounds = malloc((size_t)spec->n_spheres * sizeof(*state->bounds));
  assert(state->bounds != NULL);
  state->candidate_pairs = NULL;
  state->pair_count = state->pair_capacity = 0;
  state->positions = malloc(3 * (size_t)spec->n_spheres * sizeof(float));
  assert(state->positions != NULL);
  state->row_may_collide = malloc((size_t)spec->n_spheres);
  assert(state->row_may_collide != NULL);
  state->gravity_mass = malloc((size_t)spec->n_spheres * sizeof(double));
  assert(state->gravity_mass != NULL);
  for (int i = 0; i < spec->n_spheres; i++) {
    state->gravity_mass[i] = spec->g * spec->spheres[i].mass;
  }
  state->time_step = spec->n_spheres > 1 ? (1 / log(spec->n_spheres)) : 1;
  return state;
}

void destroy_simulator(simulator_state_t *state) {
  free(state->candidate_pairs);
  free(state->bounds);
  free(state->positions);
  free(state->row_may_collide);
  free(state->gravity_mass);
  free(state->spheres);
  free(state);
}

void update_accel_sphere(sphere_t *spheres, int n_spheres,
                         const double *gravity_mass, int i) {
  double rx = 0;
  double ry = 0;
  double rz = 0;

  const vector_t zero_vec = {0, 0, 0};
  spheres[i + n_spheres].accel = zero_vec;
  for (int j = 0; j < n_spheres; j++) {
    if (i != j) {
      vector_t i_minus_j = qsubtract(spheres[i].pos, spheres[j].pos);
      vector_t j_minus_i = scale(-1, i_minus_j);
      float dist = qsize(i_minus_j);
      double distCubed = (double)dist * dist * dist;
      vector_t force =
          scale(gravity_mass[j] / distCubed, j_minus_i);
      rx += (double)force.x;
      ry += (double)force.y;
      rz += (double)force.z;
    }
  }
  const vector_t v = {.x = rx, .y = ry, .z = rz};
  spheres[i + n_spheres].accel = v;
}


#if defined(__AVX2__)
static void update_accel_simd(sphere_t *spheres, int n,
                              const double *gravity_mass,
                              const float *positions, int i) {
  const float *px = positions, *py = positions + n, *pz = positions + 2 * n;
  __m256d ix = _mm256_set1_pd(spheres[i].pos.x);
  __m256d iy = _mm256_set1_pd(spheres[i].pos.y);
  __m256d iz = _mm256_set1_pd(spheres[i].pos.z);
  const __m128 sign = _mm_set1_ps(-0.0f);
  double rx = 0, ry = 0, rz = 0;
  int j = 0;
  for (; j + 3 < n; j += 4) {
    __m128 dx = _mm256_cvtpd_ps(
        _mm256_sub_pd(ix, _mm256_cvtps_pd(_mm_loadu_ps(px + j))));
    __m128 dy = _mm256_cvtpd_ps(
        _mm256_sub_pd(iy, _mm256_cvtps_pd(_mm_loadu_ps(py + j))));
    __m128 dz = _mm256_cvtpd_ps(
        _mm256_sub_pd(iz, _mm256_cvtps_pd(_mm_loadu_ps(pz + j))));
    __m256d xy = _mm256_add_pd(_mm256_cvtps_pd(_mm_mul_ps(dx, dx)),
                               _mm256_cvtps_pd(_mm_mul_ps(dy, dy)));
    __m128 squared =
        _mm256_cvtpd_ps(_mm256_add_pd(xy, _mm256_cvtps_pd(_mm_mul_ps(dz, dz))));
    __m128 distance = _mm256_cvtpd_ps(_mm256_sqrt_pd(_mm256_cvtps_pd(squared)));
    float d[4], fx[4], fy[4], fz[4];

    _mm_storeu_ps(d, distance);

    if (i >= j && i < j + 4)
      d[i - j] = 1;
    __m256d dd = _mm256_cvtps_pd(_mm_loadu_ps(d));
    // cube in double precision.
    __m256d cube = _mm256_mul_pd(_mm256_mul_pd(dd, dd), dd);
    __m256d quotient = _mm256_div_pd(_mm256_loadu_pd(gravity_mass + j), cube);
    __m128 c = _mm256_cvtpd_ps(quotient);
    _mm_storeu_ps(fx, _mm_mul_ps(c, _mm_xor_ps(dx, sign)));
    _mm_storeu_ps(fy, _mm_mul_ps(c, _mm_xor_ps(dy, sign)));
    _mm_storeu_ps(fz, _mm_mul_ps(c, _mm_xor_ps(dz, sign)));
    for (int lane = 0; lane < 4; lane++) {
      if (j + lane == i)
        continue;
      rx += (double)fx[lane];
      ry += (double)fy[lane];
      rz += (double)fz[lane];
    }
  }
  for (; j < n; j++) {
    if (j == i)
      continue;
    vector_t diff = qsubtract(spheres[i].pos, spheres[j].pos);
    float dist = qsize(diff);
    double distCubed = (double)dist * dist * dist;
    vector_t force =
        scale(gravity_mass[j] / distCubed, scale(-1, diff));
    rx += (double)force.x;
    ry += (double)force.y;
    rz += (double)force.z;
  }
  spheres[i + n].accel = (vector_t){rx, ry, rz};
}
#endif

// Parallel spheres; SIMD interactions.
void update_accelerations(simulator_state_t *state) {
  sphere_t *spheres = state->spheres;
  const int n = state->s_spec.n_spheres;
#if defined(__AVX2__)
  for (int j = 0; j < n; j++) {
    state->positions[j] = spheres[j].pos.x;
    state->positions[n + j] = spheres[j].pos.y;
    state->positions[2 * n + j] = spheres[j].pos.z;
  }
  cilk_for(int i = 0; i < n; i++) {
    update_accel_simd(spheres, n, state->gravity_mass, state->positions, i);
  }
#else
  cilk_for(int i = 0; i < n; i++) {
    update_accel_sphere(spheres, n, state->gravity_mass, i);
  }
#endif
}

void update_velocities(sphere_t *spheres, int n_spheres, float t) {
  cilk_for(int i = 0; i < n_spheres; i++) {
    spheres[i + n_spheres].vel =
        qadd(spheres[i].vel, scale(t, spheres[i].accel));
  }
}

void update_positions(sphere_t *spheres, int n_spheres, float t) {
  cilk_for(int i = 0; i < n_spheres; i++) {
    spheres[i + n_spheres].pos =
        qadd(spheres[i].pos, scale(t, spheres[i].vel));
  }
}

// Advance by minCollisionTime, then resolve collision (i, j).
void do_ministep(sphere_t *spheres, int n_spheres, simulator_state_t *state,
                 float minCollisionTime, int i, int j) {
  update_accelerations(state);
  update_velocities(spheres, n_spheres, minCollisionTime);
  update_positions(spheres, n_spheres, minCollisionTime);

  for (int k = 0; k < n_spheres; k++) {
    spheres[k] = spheres[k + n_spheres];
  }

  if (i == -1 || j == -1) {
    return;
  }

  vector_t distVec = qsubtract(spheres[i].pos, spheres[j].pos);
  float scale1 = 2 * spheres[j].mass /
                 (float)((double)spheres[i].mass + (double)spheres[j].mass);
  float scale2 = 2 * spheres[i].mass /
                 (float)((double)spheres[i].mass + (double)spheres[j].mass);
  float distNorm = qdot(distVec, distVec);
  vector_t velDiff = qsubtract(spheres[i].vel, spheres[j].vel);
  vector_t scaledDist = scale(qdot(velDiff, distVec) / distNorm, distVec);
  spheres[i].vel = qsubtract(spheres[i].vel, scale(scale1, scaledDist));
  spheres[j].vel = qsubtract(spheres[j].vel, scale(-1 * scale2, scaledDist));
}

// If spheres collide within the horizon, update timeToCollision.
int check_for_collision(sphere_t *spheres, int i, int j,
                        float *timeToCollision) {
  vector_t distVec = qsubtract(spheres[i].pos, spheres[j].pos);
  float dist = qsize(distVec);
  float sumRadii = (float)((double)spheres[i].r + (double)spheres[j].r);

  // Relative motion; acceleration is ignored as in the reference.
  vector_t movevec = qsubtract(spheres[j].vel, spheres[i].vel);

  // Beta Team_01: reuse relative speed.
  float relative_speed = qsize(movevec);

  float moveDist = (float)((double)relative_speed * (double)*timeToCollision);

  // Reject pairs that cannot reach each other.
  if ((double)moveDist < (double)dist - (double)sumRadii ||
      (movevec.x == 0 && movevec.y == 0 && movevec.z == 0)) {
    return 0;
  }

  vector_t unitMovevec = scale(1 / relative_speed, movevec);

  float distAlongMovevec = qdot(unitMovevec, distVec);

  // Reject spheres moving apart.
  if (distAlongMovevec <= 0) {
    return 0;
  }

  float jToMovevecDistSq =
      (float)((double)(dist * dist) -
              (double)(distAlongMovevec * distAlongMovevec));

  // Reject paths outside the combined radii.
  float sumRadiiSquared = sumRadii * sumRadii;
  if (jToMovevecDistSq >= sumRadiiSquared) {
    return 0;
  }

  float extraDist = (float)((double)sumRadiiSquared - (double)jToMovevecDistSq);

  if (extraDist < 0) {
    return 0;
  }

  float distance = (float)((double)distAlongMovevec - (double)sqrt(extraDist));

  // Reject contacts outside the time horizon.
  if (distance < 0 || moveDist < distance) {
    return 0;
  }

  *timeToCollision = distance / relative_speed;
  return 1;
}

static double get_value_in_axis(vector_t v, int axis) {
  return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

static int bounds_comparator(const void *a, const void *b) {
  const sphere_bounds_t *x = a, *y = b;
  if (x->minBound < y->minBound)
    return -1;
  if (x->minBound > y->minBound)
    return 1;
  return (x->i > y->i) - (x->i < y->i);
}

static int pair_comparator(const void *a, const void *b) {
  uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

// padding and ordered pairs, dense scenes use the row filter.
static int find_candidate_pairs(simulator_state_t *state, float timeLeft) {
  const int n = state->s_spec.n_spheres;
  const sphere_t *spheres = state->spheres;
  double axisMin[3] = {INFINITY, INFINITY, INFINITY};
  double axisMax[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (int i = 0; i < n; i++) {
    for (int axis = 0; axis < 3; axis++) {
      double start = get_value_in_axis(spheres[i].pos, axis);
      double end = start + get_value_in_axis(spheres[i].vel, axis) * timeLeft;
      double low = fmin(start, end) - spheres[i].r;
      double high = fmax(start, end) + spheres[i].r;
      if (!isfinite(low) || !isfinite(high))
        return 0;
      axisMin[axis] = fmin(axisMin[axis], low);
      axisMax[axis] = fmax(axisMax[axis], high);
    }
  }
  int chosenAxis = 0;
  for (int axis = 1; axis < 3; axis++) {
    if (axisMax[axis] - axisMin[axis] >
        axisMax[chosenAxis] - axisMin[chosenAxis])
      chosenAxis = axis;
  }
  cilk_for(int i = 0; i < n; i++) {
    double start = get_value_in_axis(spheres[i].pos, chosenAxis);
    double end =
        start + get_value_in_axis(spheres[i].vel, chosenAxis) * timeLeft;
    double travel =
        (fabs((double)spheres[i].vel.x) + fabs((double)spheres[i].vel.y) +
         fabs((double)spheres[i].vel.z)) *
        timeLeft;
    // Team_10: pad bounds for float roundoff.
    double pad = spheres[i].r + 1e-3 * (spheres[i].r + travel) +
                 1e-5 * (1 + fabs(start) + fabs(end));
    state->bounds[i] =
        (sphere_bounds_t){i, nextafter(fmin(start, end) - pad, -INFINITY),
                          nextafter(fmax(start, end) + pad, INFINITY)};
  }
  qsort(state->bounds, (size_t)n, sizeof(*state->bounds), bounds_comparator);
  state->pair_count = 0;
  const size_t limit = (size_t)n * 64 + 1024;
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      if (state->bounds[j].minBound > state->bounds[i].maxBound)
        break;
      if (state->pair_count == limit)
        return 0;
      if (state->pair_count == state->pair_capacity) {
        size_t capacity = state->pair_capacity ? 2 * state->pair_capacity : 256;
        if (capacity > limit)
          capacity = limit;
        uint64_t *pairs =
            realloc(state->candidate_pairs, capacity * sizeof(*pairs));
        assert(pairs != NULL);
        state->candidate_pairs = pairs;
        state->pair_capacity = capacity;
      }
      int a = state->bounds[i].i, b = state->bounds[j].i;
      if (a > b) {
        int tmp = a;
        a = b;
        b = tmp;
      }
      state->candidate_pairs[state->pair_count++] =
          (uint64_t)a * (uint64_t)n + (uint64_t)b;
    }
  }
  if (state->pair_count > 1)
    qsort(state->candidate_pairs, state->pair_count,
          sizeof(*state->candidate_pairs), pair_comparator);
  return 1;
}

static void scan_original(simulator_state_t *state, float horizon, float *time,
                          int *first, int *second) {
  *time = horizon;
  *first = *second = -1;
  const int n = state->s_spec.n_spheres;
  for (int i = 0; i < n; i++) {
    for (int j = i + 1; j < n; j++) {
      if (check_for_collision(state->spheres, i, j, time)) {
        *first = i;
        *second = j;
      }
    }
  }
}

void do_timestep(simulator_state_t *state, float timeStep) {
  float timeLeft = timeStep;

  // Process collisions until the time step is exhausted.
  while (timeLeft > 0.000001) {
    float minCollisionTime = timeLeft;
    int indexCollider1 = -1;
    int indexCollider2 = -1;

    if (find_candidate_pairs(state, timeLeft)) {
      const int n = state->s_spec.n_spheres;
      for (size_t k = 0; k < state->pair_count; k++) {
        int i = (int)(state->candidate_pairs[k] / (uint64_t)n);
        int j = (int)(state->candidate_pairs[k] % (uint64_t)n);
        if (check_for_collision(state->spheres, i, j, &minCollisionTime)) {
          indexCollider1 = i;
          indexCollider2 = j;
          // Rescan all pairs if rounding exceeds the sweep horizon.
          if (minCollisionTime > timeLeft) {
            scan_original(state, timeLeft, &minCollisionTime, &indexCollider1,
                          &indexCollider2);
            break;
          }
        }
      }
    } else {
      // parallel row filter, then original-order collision checks.
      const int n = state->s_spec.n_spheres;
      cilk_for(int i = 0; i < n; i++) {
        unsigned char may_collide = 0;
        for (int j = i + 1; j < n; j++) {
          float candidate_time = timeLeft;
          if (check_for_collision(state->spheres, i, j, &candidate_time)) {
            may_collide = 1;
            break;
          }
        }
        state->row_may_collide[i] = may_collide;
      }

      int rescan = 0;
      for (int i = 0; i < n && !rescan; i++) {
        if (!state->row_may_collide[i])
          continue;
        for (int j = i + 1; j < n; j++) {
          if (check_for_collision(state->spheres, i, j, &minCollisionTime)) {
            indexCollider1 = i;
            indexCollider2 = j;
            // Rescan all pairs if rounding exceeds the filter horizon.
            if (minCollisionTime > timeLeft) {
              rescan = 1;
              break;
            }
          }
        }
      }
      if (rescan) {
        scan_original(state, timeLeft, &minCollisionTime, &indexCollider1,
                      &indexCollider2);
      }
    }

    do_ministep(state->spheres, state->s_spec.n_spheres, state,
                minCollisionTime, indexCollider1, indexCollider2);

    timeLeft = timeLeft - minCollisionTime;
  }
}

sphere_t *simulate(simulator_state_t *state) {
  do_timestep(state, state->time_step);
  return state->spheres;
}
