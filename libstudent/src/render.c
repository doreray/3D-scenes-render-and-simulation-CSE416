/**
 * Author: Isabel Rosa, isarosa@mit.edu, 
 * Jay Hilton, jhilton@mit.edu, 
 * Krit Boonsiriseth, talkon@mit.edu
 **/

#include <assert.h>
#include <cilk/cilk.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../common/render.h"
#include "../include/misc_utils.h"

#define RENDER_TILE_SIZE 16

typedef struct pixel_bounds {
  int min_x, max_x, min_y, max_y;
} pixel_bounds_t;

typedef struct renderer_state {
  renderer_spec_t r_spec;
  float *img;
  // Reusable scratch storage
  unsigned char *rendered;
  pixel_bounds_t *bounds;
  int bounds_capacity;
} renderer_state_t;

renderer_state_t *init_renderer(const renderer_spec_t *spec) {
  renderer_state_t *state =
      (renderer_state_t *)malloc(sizeof(renderer_state_t));
  state->r_spec = *spec;
  int n_pixels = state->r_spec.resolution * state->r_spec.resolution;
  state->img = calloc(3ull * (size_t)n_pixels, sizeof(float));
  assert(state->img != NULL);
  state->rendered = malloc((size_t)n_pixels);
  assert(state->rendered != NULL);
  state->bounds = NULL;
  state->bounds_capacity = 0;
  return state;
}

void destroy_renderer(renderer_state_t *state) {
  free(state->bounds);
  free(state->rendered);
  free(state->img);
  free(state);
}

// Computes the ray from a given origin (usually the eye location) to the pixel (x, y)
// in image coordinates.
ray_t origin_to_pixel(renderer_state_t *state, int x, int y) {
  ray_t viewingRay;

  const float pixel_size = state->r_spec.viewport_size / state->r_spec.resolution;
  
  // Center image frame
  float us = -state->r_spec.resolution / 2 + x;
  float vs = -state->r_spec.resolution / 2 + y;

  viewingRay.origin = state->r_spec.eye;
  viewingRay.dir =
    qsubtract(
      qadd(
        scale(us * pixel_size, state->r_spec.proj_plane_u), 
        scale(vs * pixel_size, state->r_spec.proj_plane_v)
      ),
      viewingRay.origin
    );
  viewingRay.dir = scale(1 / qsize(viewingRay.dir), viewingRay.dir);

  return viewingRay;
}

// Determines whether the ray r and the sphere s intersect.
// 
// If the ray and the sphere intersect, writes the distance to the closer intersection
// to `out`, and returns 1. Otherwise, returns 0.
int ray_sphere_intersection(ray_t *r, const sphere_t* s, float *out) {
  vector_t dist = qsubtract(r->origin, s->pos);
  // Uses quadratic formula to compute intersection
  float a = qdot(r->dir, r->dir);
  float b = 2 * qdot(r->dir, dist);
  float c = (float)((double)qdot(dist, dist) - (double)(s->r * s->r));
  float discr = (float)((double)(b * b) - (double)(4 * a * c));

  if (discr >= 0) {
    // Ray hits sphere
    float sqrtdiscr = sqrtf(discr);

    float min_dist;
    if (b >= 0) {
      float sol1 = (float)((double)-b - (double)sqrtdiscr) / (2 * a);
      float sol2 = (float)(2 * (double)c) / ((double)-b - (double)sqrtdiscr);
      min_dist = min(sol1, sol2);
    } else {
      float sol1 = (float)(2 * (double)c) / ((double)-b + (double)sqrtdiscr);
      float sol2 = (float)((double)-b + (double)sqrtdiscr) / (2 * a);
      min_dist = min(sol1, sol2);
    }

    // If new_t > 0 and smaller than original t, we
    // found a new, closer ray-sphere intersection
    if (min_dist > 0) {
      *out = min_dist;
      return 1;
    }
  }

  return 0;
}

// Cached-key sort: beta Team_02, render_c_p01/p03. Original indices break ties.
typedef struct sort_entry {
  float key;
  int index;
} sort_entry_t;

static int compare_spheres(const void *a, const void *b) {
  const sort_entry_t *sa = a;
  const sort_entry_t *sb = b;
  if (sa->key < sb->key)
    return -1;
  if (sa->key > sb->key)
    return 1;
  return (sa->index > sb->index) - (sa->index < sb->index);
}

sphere_t *sort(renderer_state_t *state, const sphere_t *spheres,
               int n_spheres) {
  size_t count = n_spheres > 0 ? (size_t)n_spheres : 1;
  sphere_t *out = malloc(count * sizeof(*out));
  sort_entry_t *entries = malloc(count * sizeof(*entries));
  assert(out != NULL && entries != NULL);
  int finite_keys = 1;
  for (int i = 0; i < n_spheres; i++) {
    float d = qdist(spheres[i].pos, state->r_spec.eye);
    entries[i] = (sort_entry_t){d * d - spheres[i].r * spheres[i].r, i};
    finite_keys &= isfinite(entries[i].key);
  }
  if (finite_keys) {
    qsort(entries, (size_t)n_spheres, sizeof(*entries), compare_spheres);
  } else {
    // Keep original comparisons for non-finite keys.
    for (int i = 1; i < n_spheres; i++) {
      sort_entry_t key = entries[i];
      int j = i - 1;
      while (j >= 0 && entries[j].key > key.key) {
        entries[j + 1] = entries[j];
        j--;
      }
      entries[j + 1] = key;
    }
  }
  for (int i = 0; i < n_spheres; i++)
    out[i] = spheres[entries[i].index];
  free(entries);
  return out;
}

void set_pixel(renderer_state_t *state, int x, int y, float red, float green, float blue) {
  state->img[(x + y * state->r_spec.resolution) * 3 + 0] = min((float)red, 1.0);
  state->img[(x + y * state->r_spec.resolution) * 3 + 1] = min((float)green, 1.0);
  state->img[(x + y * state->r_spec.resolution) * 3 + 2] = min((float)blue, 1.0);
}



const float *render(renderer_state_t *state, const sphere_t *spheres,
                    int n_spheres) {
  sphere_t *sorted_spheres = sort(state, spheres, n_spheres);
  assert(sorted_spheres != NULL);

  float pixel_size = state->r_spec.viewport_size / state->r_spec.resolution;
  int resolution = state->r_spec.resolution;
  int n_pixels = resolution * resolution;

  // Clear the previous frame.
  memset(state->img, 0, 3ull * (size_t)n_pixels * sizeof(float));

  unsigned char *rendered = state->rendered;
  memset(rendered, 0, (size_t)n_pixels);

  // Precompute shared projection bounds.
  if (n_spheres > state->bounds_capacity) {
    pixel_bounds_t *new_bounds =
        realloc(state->bounds, (size_t)n_spheres * sizeof(*new_bounds));
    assert(new_bounds != NULL);
    state->bounds = new_bounds;
    state->bounds_capacity = n_spheres;
  }
  pixel_bounds_t *bounds = state->bounds;

  for (int i = 0; i < n_spheres; i++) {
    sphere_t curr_sphere = sorted_spheres[i];
    float curr_x = curr_sphere.pos.x;
    float curr_y = curr_sphere.pos.y;
    float curr_z = curr_sphere.pos.z;

    float curr_r = curr_sphere.r;

    // Bounding-cube corners.
    vector_t corner0 = {
        .x = curr_x + curr_r, .y = curr_y + curr_r, .z = curr_z + curr_r};
    vector_t corner1 = {
        .x = curr_x + curr_r, .y = curr_y + curr_r, .z = curr_z - curr_r};
    vector_t corner2 = {
        .x = curr_x + curr_r, .y = curr_y - curr_r, .z = curr_z + curr_r};
    vector_t corner3 = {
        .x = curr_x - curr_r, .y = curr_y + curr_r, .z = curr_z + curr_r};
    vector_t corner4 = {
        .x = curr_x + curr_r, .y = curr_y - curr_r, .z = curr_z - curr_r};
    vector_t corner5 = {
        .x = curr_x - curr_r, .y = curr_y + curr_r, .z = curr_z - curr_r};
    vector_t corner6 = {
        .x = curr_x - curr_r, .y = curr_y - curr_r, .z = curr_z + curr_r};
    vector_t corner7 = {
        .x = curr_x - curr_r, .y = curr_y - curr_r, .z = curr_z - curr_r};

    vector_t corners[8] = {corner0, corner1, corner2, corner3,
                           corner4, corner5, corner6, corner7};

    vector_t p_normal =
        qcross(state->r_spec.proj_plane_u, state->r_spec.proj_plane_v);

    float min_t = INFINITY, min_s = INFINITY, max_t = -INFINITY,
          max_s = -INFINITY;

    // Project corners onto the image plane
    for (int j = 0; j < 8; j++) {
      vector_t corner = corners[j];

      // Intersect the eye-to-corner line with the plane
      float denom = qdot(p_normal, qsubtract(corner, state->r_spec.eye));
      if (denom == 0)
        continue;
      float c = -qdot(p_normal, state->r_spec.eye) / denom;

      vector_t p =
          qadd(state->r_spec.eye, scale(c, qsubtract(corner, state->r_spec.eye)));

      // Plane coordinates
      float t = qdot(p, state->r_spec.proj_plane_u);
      float s = qdot(p, state->r_spec.proj_plane_v);

      min_t = (t < min_t) ? t : min_t;
      min_s = (s < min_s) ? s : min_s;
      max_t = (t > max_t) ? t : max_t;
      max_s = (s > max_s) ? s : max_s;
    }

    // Convert to pixel bounds
    int min_x = (int)floorf(min_t / pixel_size + resolution / 2.0f) - 1;
    int max_x = (int)ceilf(max_t / pixel_size + resolution / 2.0f) + 1;
    int min_y = (int)floorf(min_s / pixel_size + resolution / 2.0f) - 1;
    int max_y = (int)ceilf(max_s / pixel_size + resolution / 2.0f) + 1;

    min_x = max(min_x, 0);
    min_y = max(min_y, 0);
    max_x = min(max_x, resolution - 1);
    max_y = min(max_y, resolution - 1);

    bounds[i] = (pixel_bounds_t){min_x, max_x, min_y, max_y};
  }

  // bin spheres into 16x16 tiles
  const int across = (resolution + RENDER_TILE_SIZE - 1) / RENDER_TILE_SIZE;
  const int n_tiles = across * across;
  size_t *offsets = calloc((size_t)n_tiles + 1, sizeof(*offsets));
  size_t *next = malloc((size_t)n_tiles * sizeof(*next));
  assert(offsets != NULL && next != NULL);
  for (int i = 0; i < n_spheres; i++) {
    pixel_bounds_t box = bounds[i];
    if (box.min_x > box.max_x || box.min_y > box.max_y)
      continue;
    for (int ty = box.min_y / RENDER_TILE_SIZE;
         ty <= box.max_y / RENDER_TILE_SIZE; ty++) {
      for (int tx = box.min_x / RENDER_TILE_SIZE;
           tx <= box.max_x / RENDER_TILE_SIZE; tx++) {
        offsets[ty * across + tx + 1]++;
      }
    }
  }
  for (int tile = 0; tile < n_tiles; tile++)
    offsets[tile + 1] += offsets[tile];
  memcpy(next, offsets, (size_t)n_tiles * sizeof(*next));
  size_t n_candidates = offsets[n_tiles];
  int *candidates =
      malloc((n_candidates ? n_candidates : 1) * sizeof(*candidates));
  assert(candidates != NULL);
  for (int i = 0; i < n_spheres; i++) {
    pixel_bounds_t box = bounds[i];
    if (box.min_x > box.max_x || box.min_y > box.max_y)
      continue;
    for (int ty = box.min_y / RENDER_TILE_SIZE;
         ty <= box.max_y / RENDER_TILE_SIZE; ty++) {
      for (int tx = box.min_x / RENDER_TILE_SIZE;
           tx <= box.max_x / RENDER_TILE_SIZE; tx++) {
        candidates[next[ty * across + tx]++] = i;
      }
    }
  }
  free(next);

  // Each tile owns its pixels and caches rays locally
  cilk_for(int tile = 0; tile < n_tiles; tile++) {
    const int x0 = (tile % across) * RENDER_TILE_SIZE;
    const int y0 = (tile / across) * RENDER_TILE_SIZE;
    const int x1 = min(x0 + RENDER_TILE_SIZE, resolution);
    const int y1 = min(y0 + RENDER_TILE_SIZE, resolution);
    unsigned char ray_ready[RENDER_TILE_SIZE * RENDER_TILE_SIZE] = {0};
    ray_t rays[RENDER_TILE_SIZE * RENDER_TILE_SIZE];
    int remaining = (x1 - x0) * (y1 - y0);
    for (size_t candidate = offsets[tile];
         candidate < offsets[tile + 1] && remaining; candidate++) {
      const int i = candidates[candidate];
      pixel_bounds_t box = bounds[i];
      sphere_t curr_sphere = sorted_spheres[i];
      for (int y = max(y0, box.min_y); y <= min(y1 - 1, box.max_y); y++) {
        for (int x = max(x0, box.min_x); x <= min(x1 - 1, box.max_x); x++) {
          int index = y * resolution + x;

          // Skip pixels already colored by an earlier sphere
          if (rendered[index])
            continue;

          // Cache each pixel ray once per frame
          int local = (y - y0) * RENDER_TILE_SIZE + x - x0;
          if (!ray_ready[local]) {
            rays[local] = origin_to_pixel(state, x, y);
            ray_ready[local] = 1;
          }
          ray_t ray = rays[local];

          float t = INFINITY;
          if (!ray_sphere_intersection(&ray, &curr_sphere, &t))
            continue;

          material_t currentMat = curr_sphere.mat;

          vector_t intersection = qadd(ray.origin, scale(t, ray.dir));
          // Surface normal
          vector_t normal = qsubtract(intersection, curr_sphere.pos);
          float n_size = qsize(normal);
          normal = scale(1 / n_size, normal);

          double red = 0;
          double green = 0;
          double blue = 0;

          for (int j = 0; j < state->r_spec.n_lights; j++) {
            light_t currentLight = state->r_spec.lights[j];
            vector_t intersection_to_light =
                qsubtract(currentLight.pos, intersection);
            if (qdot(normal, intersection_to_light) <= 0)
              continue;

            ray_t lightRay;
            lightRay.origin = intersection;
            lightRay.dir =
                scale(1 / qsize(intersection_to_light), intersection_to_light);

            // Lambert shading
            float lambert = qdot(lightRay.dir, normal);
            red += (double)(currentLight.intensity.red *
                            currentMat.diffuse.red * lambert);
            green += (double)(currentLight.intensity.green *
                              currentMat.diffuse.green * lambert);
            blue += (double)(currentLight.intensity.blue *
                             currentMat.diffuse.blue * lambert);
          }

          set_pixel(state, x, y, red, green, blue);

          rendered[index] = 1;
          remaining--;
        }
      }
    }
  }

  free(candidates);
  free(offsets);
  free(sorted_spheres);
  return state->img;
}
