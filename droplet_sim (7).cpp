/*
 * Optimized Droplet Breakup Simulation - C++ Version
 * 
 * Compile with:
 *   g++ -O3 -march=native -o droplet_sim droplet_sim.cpp -lm
 * 
 * Or with OpenMP for parallelization:
 *   g++ -O3 -march=native -fopenmp -o droplet_sim droplet_sim.cpp -lm
 * 
 * Run:
 *   ./droplet_sim [index_val]
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <unordered_map>
#include <fstream>
#include <chrono>

using namespace std;

//------------------------------------------------------------------------------
// PARAMETERS
//------------------------------------------------------------------------------

// Droplet parameters
const double D_drops_init = 1.0;
const int Nv_init = 300;
const double L0_init = D_drops_init * sin(M_PI / Nv_init);
const double A0_init = 0.25 * Nv_init * (L0_init * L0_init) / tan(M_PI / Nv_init);
const double rho = 1.0;
const double M_init = rho * A0_init;
const double m_init = M_init / Nv_init;

// Obstacle array parameters
const double Spacing_Ratio = 0.6;
const double D_obsts = (1.0 / 6.0) * D_drops_init;
const double min_obsts_gap = Spacing_Ratio * D_drops_init;
const double min_walls_gap = 0.0 * D_obsts;

const double obsts_box_width = 100.0 * D_obsts;
const double obsts_box_height = 1.5 * obsts_box_width;

const double obsts_box_top = obsts_box_height / 2.0;
const double obsts_box_bottom = -obsts_box_height / 2.0;
const double obsts_box_left = -obsts_box_width / 2.0;
const double obsts_box_right = obsts_box_width / 2.0;

const int max_tries = 15000;

// Droplet initialization parameters
const double min_drops_gap = 0.5 * D_drops_init;
const double drops_box_width = 0.5 * obsts_box_width / 5.0;
const double drops_box_height = 0.5 * obsts_box_height / 5.0;
const double drops_box_bottom = obsts_box_top + D_drops_init / 2.0;
const double drops_box_top_bound = drops_box_bottom + drops_box_height;
const double drops_box_left = -drops_box_width / 2.0;
const double drops_box_right = drops_box_width / 2.0;

int N_drops_init = 1;

// Grid parameters
const double grid_top = drops_box_top_bound + D_drops_init;
const double grid_bottom = obsts_box_bottom - 5.0 * D_drops_init;
const double grid_left = obsts_box_left;
const double grid_right = obsts_box_right;

const double x_range = grid_right - grid_left;
const double y_range = grid_top - grid_bottom;

const double cell_size_obsts = 0.5 * (D_obsts + L0_init);
const int cols_obsts = (int)ceil(x_range / cell_size_obsts);
const int rows_obsts = (int)ceil(y_range / cell_size_obsts);

const double cell_size_drops = 5.0 * L0_init;
const int cols_drops = (int)ceil(x_range / cell_size_drops);
const int rows_drops = (int)ceil(y_range / cell_size_drops);

// Force parameters
const double g = 1.0;
const double t_grav = sqrt(D_drops_init / g);

const double gamma_da = 0.2 * M_init * g;
const double kl = 0.1 * gamma_da / D_drops_init;
const double ka = 3e4 * M_init * g / (D_drops_init * D_drops_init * D_drops_init);
const double k_pw = 10.0 * M_init * g / D_drops_init;  // Obstacle repulsion
const double k_pp = 10.0 * M_init * g / D_drops_init;  // Droplet-droplet

const double drag_coeff = 5.0 * M_init * g * t_grav / D_drops_init;
const double mu = 0.0;

// Breakup parameters
const double min_sep_frac = 0.33;            // Moderate separation requirement
const double min_dist_breakup_factor = 7.0; 
const double pinch_aspect_threshold = 1.8;

// Time integration
const double dt = 1e-4 * t_grav;

// Verlet list parameters
const double skin_distance = 0.5 * L0_init;
const int verlet_rebuild_freq = 20;
const double max_displacement_sq = (0.5 * skin_distance) * (0.5 * skin_distance);

// Simulation control
const int viz_interval = 5000;
const int save_interval = 1000;   // Check breakup less often (was 500)
const int max_timesteps = 10000000;

// Exit condition: stop when all droplets pass below this y-value
const double exit_y_threshold = obsts_box_bottom - 2.0 * D_drops_init;

//------------------------------------------------------------------------------
// UTILITY FUNCTIONS
//------------------------------------------------------------------------------

double rand_uniform(double a, double b) {
    return a + (b - a) * ((double)rand() / RAND_MAX);
}

inline long long cell_key(int row, int col) {
    return ((long long)row << 32) | (unsigned int)col;
}

inline void grid_assign_simple(double x, double y, double cell_size, 
                                double grid_left, double grid_bottom,
                                int &row, int &col) {
    col = (int)((x - grid_left) / cell_size);
    row = (int)((y - grid_bottom) / cell_size);
}

//------------------------------------------------------------------------------
// DATA STRUCTURES
//------------------------------------------------------------------------------

struct Simulation {
    // Obstacles (static)
    vector<double> x_obsts, y_obsts;
    unordered_map<long long, vector<int>> obst_grid;
    
    // Droplet vertices (flat arrays)
    vector<double> x, y, vx, vy, ax, ay;
    
    // Per-droplet data
    vector<double> L0_array;
    vector<int> n_verts_per_drop;
    vector<int> drop_starts;
    int n_droplets;
    int total_verts;
    
    // Per-vertex precomputed constants
    vector<double> mass_per_vert;
    vector<double> drag_per_vert;
    vector<int> droplet_ids;
    
    // Per-droplet precomputed constants
    vector<double> tan_pi_Nv;
    vector<double> A0_array;
    
    // Neighbor list
    vector<vector<int>> neighbors;
    vector<double> x_at_rebuild, y_at_rebuild;
    int steps_since_rebuild;
    
    // Trajectory history for output
    vector<vector<vector<double>>> x_history;  // [timestep][droplet][vertex]
    vector<vector<vector<double>>> y_history;
    vector<vector<double>> L0_history;         // [timestep][droplet]
};

//------------------------------------------------------------------------------
// INITIALIZATION
//------------------------------------------------------------------------------

void init_obstacles(Simulation &sim) {
    sim.x_obsts.push_back(rand_uniform(obsts_box_left + 0.5*D_obsts, 
                                        obsts_box_right - 0.5*D_obsts));
    sim.y_obsts.push_back(rand_uniform(obsts_box_bottom + 0.5*D_obsts, 
                                        obsts_box_top - 0.5*D_obsts));
    
    double min_dist_sq = (min_obsts_gap + D_obsts) * (min_obsts_gap + D_obsts);
    int num_tries = 0;
    
    while (num_tries < max_tries) {
        double x_new = rand_uniform(obsts_box_left + 0.5*D_obsts, 
                                     obsts_box_right - 0.5*D_obsts);
        double y_new = rand_uniform(obsts_box_bottom + 0.5*D_obsts, 
                                     obsts_box_top - 0.5*D_obsts);
        
        bool valid = true;
        for (size_t i = 0; i < sim.x_obsts.size(); i++) {
            double dx = x_new - sim.x_obsts[i];
            double dy = y_new - sim.y_obsts[i];
            if (dx*dx + dy*dy < min_dist_sq) {
                valid = false;
                break;
            }
        }
        
        if (valid) {
            sim.x_obsts.push_back(x_new);
            sim.y_obsts.push_back(y_new);
            num_tries = 0;
        } else {
            num_tries++;
        }
    }
    
    // Build obstacle grid
    for (size_t i = 0; i < sim.x_obsts.size(); i++) {
        int row, col;
        grid_assign_simple(sim.x_obsts[i], sim.y_obsts[i], cell_size_obsts,
                           grid_left, grid_bottom, row, col);
        sim.obst_grid[cell_key(row, col)].push_back(i);
    }
}

void init_droplets(Simulation &sim) {
    vector<double> x_centers, y_centers;
    double d = D_drops_init / 2.0;
    
    x_centers.push_back(rand_uniform(drops_box_left + d, drops_box_right - d));
    y_centers.push_back(rand_uniform(drops_box_bottom + d, drops_box_top_bound - d));
    
    double min_dist_sq = (min_drops_gap + D_drops_init) * (min_drops_gap + D_drops_init);
    while ((int)x_centers.size() < N_drops_init) {
        double x_new = rand_uniform(drops_box_left + d, drops_box_right - d);
        double y_new = rand_uniform(drops_box_bottom + d, drops_box_top_bound - d);
        
        bool valid = true;
        for (size_t i = 0; i < x_centers.size(); i++) {
            double dx = x_new - x_centers[i];
            double dy = y_new - y_centers[i];
            if (dx*dx + dy*dy < min_dist_sq) {
                valid = false;
                break;
            }
        }
        if (valid) {
            x_centers.push_back(x_new);
            y_centers.push_back(y_new);
        }
    }
    
    sim.n_droplets = x_centers.size();
    sim.n_verts_per_drop.resize(sim.n_droplets, Nv_init);
    sim.total_verts = sim.n_droplets * Nv_init;
    
    sim.x.resize(sim.total_verts);
    sim.y.resize(sim.total_verts);
    sim.vx.resize(sim.total_verts, 0.0);
    sim.vy.resize(sim.total_verts, 0.0);
    sim.ax.resize(sim.total_verts, 0.0);
    sim.ay.resize(sim.total_verts, 0.0);
    
    sim.L0_array.resize(sim.n_droplets, L0_init);
    sim.droplet_ids.resize(sim.total_verts);
    
    sim.drop_starts.resize(sim.n_droplets + 1);
    sim.drop_starts[0] = 0;
    
    int idx = 0;
    for (int drop = 0; drop < sim.n_droplets; drop++) {
        sim.drop_starts[drop + 1] = sim.drop_starts[drop] + sim.n_verts_per_drop[drop];
        
        for (int v = 0; v < Nv_init; v++) {
            double theta = 2.0 * M_PI * v / Nv_init;
            sim.x[idx] = x_centers[drop] + d * cos(theta);
            sim.y[idx] = y_centers[drop] + d * sin(theta);
            sim.droplet_ids[idx] = drop;
            idx++;
        }
    }
}

void compute_per_vertex_constants(Simulation &sim) {
    sim.mass_per_vert.resize(sim.total_verts);
    sim.drag_per_vert.resize(sim.total_verts);
    
    for (int d = 0; d < sim.n_droplets; d++) {
        int Nv = sim.n_verts_per_drop[d];
        double L0 = sim.L0_array[d];
        double tan_pi_nv = tan(M_PI / Nv);
        double m = rho * 0.25 * (L0 * L0) / tan_pi_nv;
        
        // Drag scales with mass so terminal velocity is constant
        // v_terminal = m * g / drag  =>  drag = m * g / v_terminal
        // We want same v_terminal for all droplets, so drag ∝ mass
        double drag_v = (drag_coeff / Nv_init) * (m / m_init);
        
        for (int i = sim.drop_starts[d]; i < sim.drop_starts[d + 1]; i++) {
            sim.mass_per_vert[i] = m;
            sim.drag_per_vert[i] = drag_v;
        }
    }
}

void compute_droplet_constants(Simulation &sim) {
    sim.tan_pi_Nv.resize(sim.n_droplets);
    sim.A0_array.resize(sim.n_droplets);
    
    for (int d = 0; d < sim.n_droplets; d++) {
        int Nv = sim.n_verts_per_drop[d];
        double L0 = sim.L0_array[d];
        sim.tan_pi_Nv[d] = tan(M_PI / Nv);
        sim.A0_array[d] = 0.25 * Nv * (L0 * L0) / sim.tan_pi_Nv[d];
    }
}

//------------------------------------------------------------------------------
// NEIGHBOR LIST
//------------------------------------------------------------------------------

void build_neighbor_list(Simulation &sim) {
    if (sim.total_verts == 0) {
        sim.neighbors.clear();
        return;
    }
    
    // Build grid for droplet vertices
    unordered_map<long long, vector<int>> grid_dict;
    for (int i = 0; i < sim.total_verts; i++) {
        int row, col;
        grid_assign_simple(sim.x[i], sim.y[i], cell_size_drops,
                           grid_left, grid_bottom, row, col);
        grid_dict[cell_key(row, col)].push_back(i);
    }
    
    double cutoff = 2.0 * L0_init + skin_distance;
    double cutoff_sq = cutoff * cutoff;
    
    sim.neighbors.clear();
    sim.neighbors.resize(sim.total_verts);
    
    for (int i = 0; i < sim.total_verts; i++) {
        int drop_i = sim.droplet_ids[i];
        int row, col;
        grid_assign_simple(sim.x[i], sim.y[i], cell_size_drops,
                           grid_left, grid_bottom, row, col);
        
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                int nr = row + dr;
                int nc = col + dc;
                if (nr < 0 || nr >= rows_drops || nc < 0 || nc >= cols_drops)
                    continue;
                
                auto it = grid_dict.find(cell_key(nr, nc));
                if (it == grid_dict.end()) continue;
                
                for (int j : it->second) {
                    if (j <= i) continue;
                    if (sim.droplet_ids[j] == drop_i) continue;
                    
                    double dx = sim.x[i] - sim.x[j];
                    double dy = sim.y[i] - sim.y[j];
                    
                    if (dx*dx + dy*dy < cutoff_sq) {
                        sim.neighbors[i].push_back(j);
                    }
                }
            }
        }
    }
    
    sim.x_at_rebuild = sim.x;
    sim.y_at_rebuild = sim.y;
    sim.steps_since_rebuild = 0;
}

bool check_max_displacement(Simulation &sim) {
    for (int i = 0; i < sim.total_verts; i++) {
        double dx = sim.x[i] - sim.x_at_rebuild[i];
        double dy = sim.y[i] - sim.y_at_rebuild[i];
        if (dx*dx + dy*dy > max_displacement_sq) {
            return true;
        }
    }
    return false;
}

//------------------------------------------------------------------------------
// FORCE FUNCTIONS
//------------------------------------------------------------------------------

void compute_pp_forces_newton3(Simulation &sim, vector<double> &Fx, vector<double> &Fy) {
    for (int i = 0; i < sim.total_verts; i++) {
        int drop_i = sim.droplet_ids[i];
        
        for (int j : sim.neighbors[i]) {
            int drop_j = sim.droplet_ids[j];
            
            double dx = sim.x[i] - sim.x[j];
            double dy = sim.y[i] - sim.y[j];
            double dist_sq = dx*dx + dy*dy;
            
            double L_avg = 0.5 * (sim.L0_array[drop_i] + sim.L0_array[drop_j]);
            double L_avg_sq = L_avg * L_avg;
            
            if (dist_sq < L_avg_sq && dist_sq > 1e-12) {
                double dist = sqrt(dist_sq);
                double force_mag = k_pp * Nv_init * (L_avg - dist);
                double force_over_dist = force_mag / dist;
                
                double fx = force_over_dist * dx - mu * (sim.vx[i] - sim.vx[j]);
                double fy = force_over_dist * dy - mu * (sim.vy[i] - sim.vy[j]);
                
                Fx[i] += fx;
                Fy[i] += fy;
                Fx[j] -= fx;
                Fy[j] -= fy;
            }
        }
    }
}

void compute_obstacle_forces(Simulation &sim, vector<double> &Fx, vector<double> &Fy) {
    for (int i = 0; i < sim.total_verts; i++) {
        int drop_i = sim.droplet_ids[i];
        int Nv_i = sim.n_verts_per_drop[drop_i];
        double L_avg = 0.5 * (D_obsts + sim.L0_array[drop_i]);
        double L_avg_sq = L_avg * L_avg;
        
        int row, col;
        grid_assign_simple(sim.x[i], sim.y[i], cell_size_obsts,
                           grid_left, grid_bottom, row, col);
        
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                int nr = row + dr;
                int nc = col + dc;
                
                auto it = sim.obst_grid.find(cell_key(nr, nc));
                if (it == sim.obst_grid.end()) continue;
                
                for (int o : it->second) {
                    double dx = sim.x[i] - sim.x_obsts[o];
                    double dy = sim.y[i] - sim.y_obsts[o];
                    double dist_sq = dx*dx + dy*dy;
                    
                    if (dist_sq < L_avg_sq && dist_sq > 1e-12) {
                        double dist = sqrt(dist_sq);
                        double force_mag = k_pw * Nv_i * (L_avg - dist);
                        double force_over_dist = force_mag / dist;
                        Fx[i] += force_over_dist * dx;
                        Fy[i] += force_over_dist * dy;
                    }
                }
            }
        }
    }
}

void compute_external_forces(Simulation &sim, vector<double> &Fx, vector<double> &Fy) {
    for (int i = 0; i < sim.total_verts; i++) {
        Fx[i] += -sim.drag_per_vert[i] * sim.vx[i];
        Fy[i] += -sim.drag_per_vert[i] * sim.vy[i] - sim.mass_per_vert[i] * g;
    }
}

void compute_internal_forces_fused(Simulation &sim, int drop_idx, 
                                    vector<double> &Fx, vector<double> &Fy) {
    int s = sim.drop_starts[drop_idx];
    int e = sim.drop_starts[drop_idx + 1];
    int Nv = e - s;
    double L0 = sim.L0_array[drop_idx];
    double A0 = sim.A0_array[drop_idx];
    
    // Temporary arrays for neighbor differences
    vector<double> dx_next(Nv), dy_next(Nv), dx_prev(Nv), dy_prev(Nv);
    vector<double> l_next(Nv), l_prev(Nv);
    
    // Compute neighbor differences and edge lengths
    for (int i = 0; i < Nv; i++) {
        int curr = s + i;
        int next = s + (i + 1) % Nv;
        int prev = s + (i - 1 + Nv) % Nv;
        
        dx_next[i] = sim.x[next] - sim.x[curr];
        dy_next[i] = sim.y[next] - sim.y[curr];
        dx_prev[i] = sim.x[prev] - sim.x[curr];
        dy_prev[i] = sim.y[prev] - sim.y[curr];
        
        l_next[i] = sqrt(dx_next[i]*dx_next[i] + dy_next[i]*dy_next[i]);
        l_prev[i] = sqrt(dx_prev[i]*dx_prev[i] + dy_prev[i]*dy_prev[i]);
        
        if (l_next[i] < 1e-12) l_next[i] = 1e-12;
        if (l_prev[i] < 1e-12) l_prev[i] = 1e-12;
    }
    
    // Signed area (shoelace formula)
    double A_sign = 0.0;
    for (int i = 0; i < Nv; i++) {
        int curr = s + i;
        int next = s + (i + 1) % Nv;
        A_sign += sim.x[curr] * sim.y[next] - sim.x[next] * sim.y[curr];
    }
    A_sign *= 0.5;
    
    double A = fabs(A_sign);
    double sign = (A_sign > 0) ? 1.0 : -1.0;
    
    // Area force factor
    double area_factor = -sign * 0.5 * ka * (A - A0);
    
    // Compute forces
    double pre_bond = kl * Nv;
    
    for (int i = 0; i < Nv; i++) {
        int curr = s + i;
        int next_idx = (i + 1) % Nv;
        int prev_idx = (i - 1 + Nv) % Nv;
        
        // Get y values for area force
        double y_next = sim.y[s + next_idx];
        double y_prev = sim.y[s + prev_idx];
        double x_next = sim.x[s + next_idx];
        double x_prev = sim.x[s + prev_idx];
        
        // Area force
        double Fx_area = area_factor * (y_next - y_prev);
        double Fy_area = area_factor * (x_prev - x_next);
        
        // Bond length force
        double F1_bond = 1.0 - L0 / l_prev[i];
        double F2_bond = 1.0 - L0 / l_next[i];
        
        double Fx_bond = pre_bond * (dx_prev[i] * F1_bond + dx_next[i] * F2_bond);
        double Fy_bond = pre_bond * (dy_prev[i] * F1_bond + dy_next[i] * F2_bond);
        
        // Surface tension
        double Fx_surf = gamma_da * (dx_next[i] / l_next[i] + dx_prev[i] / l_prev[i]);
        double Fy_surf = gamma_da * (dy_next[i] / l_next[i] + dy_prev[i] / l_prev[i]);
        
        Fx[curr] += Fx_area + Fx_bond + Fx_surf;
        Fy[curr] += Fy_area + Fy_bond + Fy_surf;
    }
}

void compute_accelerations(Simulation &sim) {
    if (sim.total_verts == 0) return;
    
    vector<double> Fx(sim.total_verts, 0.0);
    vector<double> Fy(sim.total_verts, 0.0);
    
    // PP forces (skip if 1 droplet)
    if (sim.n_droplets > 1 && !sim.neighbors.empty()) {
        compute_pp_forces_newton3(sim, Fx, Fy);
    }
    
    // Obstacle forces
    compute_obstacle_forces(sim, Fx, Fy);
    
    // External forces
    compute_external_forces(sim, Fx, Fy);
    
    // Internal forces
    for (int d = 0; d < sim.n_droplets; d++) {
        compute_internal_forces_fused(sim, d, Fx, Fy);
    }
    
    // Convert to accelerations
    for (int i = 0; i < sim.total_verts; i++) {
        sim.ax[i] = Fx[i] / sim.mass_per_vert[i];
        sim.ay[i] = Fy[i] / sim.mass_per_vert[i];
    }
}

//------------------------------------------------------------------------------
// BREAKUP
//------------------------------------------------------------------------------

bool check_pinch_heuristic(Simulation &sim, int drop_idx) {
    int s = sim.drop_starts[drop_idx];
    int e = sim.drop_starts[drop_idx + 1];
    
    double x_min = sim.x[s], x_max = sim.x[s];
    double y_min = sim.y[s], y_max = sim.y[s];
    
    for (int i = s + 1; i < e; i++) {
        if (sim.x[i] < x_min) x_min = sim.x[i];
        if (sim.x[i] > x_max) x_max = sim.x[i];
        if (sim.y[i] < y_min) y_min = sim.y[i];
        if (sim.y[i] > y_max) y_max = sim.y[i];
    }
    
    double width = x_max - x_min;
    double height = y_max - y_min;
    double min_dim = (width < height) ? width : height;
    
    if (min_dim < 1e-12) return true;
    
    double aspect = ((width > height) ? width : height) / min_dim;
    return aspect > pinch_aspect_threshold;
}

// Simplified closest pair (brute force for now - can optimize later)
pair<double, pair<int, int>> closest_pair_with_constraint(
    vector<double> &x, vector<double> &y, int Nv, double min_sep_frac) {
    
    // Compute perimeter
    vector<double> l_array(Nv);
    double perimeter = 0.0;
    for (int i = 0; i < Nv; i++) {
        int next = (i + 1) % Nv;
        double dx = x[next] - x[i];
        double dy = y[next] - y[i];
        l_array[i] = sqrt(dx*dx + dy*dy);
        perimeter += l_array[i];
    }
    
    // Cumulative arc length
    vector<double> cumsum(Nv + 1);
    cumsum[0] = 0;
    for (int i = 0; i < Nv; i++) {
        cumsum[i + 1] = cumsum[i] + l_array[i];
    }
    
    double min_arc = perimeter * min_sep_frac;
    double min_dist_sq = 1e30;
    int best_i = -1, best_j = -1;
    
    // Brute force O(N^2) - could use divide-and-conquer for O(N log N)
    for (int i = 0; i < Nv; i++) {
        for (int j = i + 1; j < Nv; j++) {
            double d_sq = (x[i] - x[j])*(x[i] - x[j]) + (y[i] - y[j])*(y[i] - y[j]);
            
            // Arc distance
            double dist1 = cumsum[j] - cumsum[i];
            double dist2 = perimeter - dist1;
            double arc_dist = (dist1 < dist2) ? dist1 : dist2;
            
            if (d_sq < min_dist_sq && arc_dist > min_arc) {
                min_dist_sq = d_sq;
                best_i = i;
                best_j = j;
            }
        }
    }
    
    return {min_dist_sq, {best_i, best_j}};
}

void check_breakup(Simulation &sim) {
    if (sim.n_droplets == 0) return;
    
    vector<vector<double>> new_x, new_y, new_vx, new_vy;
    vector<double> new_L0;
    
    for (int d = 0; d < sim.n_droplets; d++) {
        int s = sim.drop_starts[d];
        int e = sim.drop_starts[d + 1];
        int Nv = e - s;
        double L0 = sim.L0_array[d];
        
        // Extract droplet vertices
        vector<double> xd(sim.x.begin() + s, sim.x.begin() + e);
        vector<double> yd(sim.y.begin() + s, sim.y.begin() + e);
        vector<double> vxd(sim.vx.begin() + s, sim.vx.begin() + e);
        vector<double> vyd(sim.vy.begin() + s, sim.vy.begin() + e);
        
        // Full breakup check (no aspect ratio heuristic - always check)
        double sin_pi_Nv = sin(M_PI / Nv);
        double min_dist_breakup = (L0 / sin_pi_Nv) / min_dist_breakup_factor;
        double min_dist_breakup_sq = min_dist_breakup * min_dist_breakup;
        
        auto result = closest_pair_with_constraint(xd, yd, Nv, min_sep_frac);
        double min_dist_sq = result.first;
        int idx_i = result.second.first;
        int idx_j = result.second.second;
        
        if (min_dist_sq < min_dist_breakup_sq && idx_i >= 0) {
            int i_min = (idx_i < idx_j) ? idx_i : idx_j;
            int i_max = (idx_i > idx_j) ? idx_i : idx_j;
            
            // Fragment 1: i_min to i_max inclusive
            vector<double> x1(xd.begin() + i_min, xd.begin() + i_max + 1);
            vector<double> y1(yd.begin() + i_min, yd.begin() + i_max + 1);
            vector<double> vx1(vxd.begin() + i_min, vxd.begin() + i_max + 1);
            vector<double> vy1(vyd.begin() + i_min, vyd.begin() + i_max + 1);
            
            // Fragment 2: rest
            vector<double> x2, y2, vx2, vy2;
            for (int i = 0; i < i_min; i++) {
                x2.push_back(xd[i]);
                y2.push_back(yd[i]);
                vx2.push_back(vxd[i]);
                vy2.push_back(vyd[i]);
            }
            for (int i = i_max + 1; i < Nv; i++) {
                x2.push_back(xd[i]);
                y2.push_back(yd[i]);
                vx2.push_back(vxd[i]);
                vy2.push_back(vyd[i]);
            }
            
            // Only break if BOTH fragments have enough vertices
            // Otherwise keep original droplet
            const int MIN_VERTICES = 10;
            if (x1.size() >= MIN_VERTICES && x2.size() >= MIN_VERTICES) {
                // Add both fragments
                for (int f = 0; f < 2; f++) {
                    vector<double> &xf = (f == 0) ? x1 : x2;
                    vector<double> &yf = (f == 0) ? y1 : y2;
                    vector<double> &vxf = (f == 0) ? vx1 : vx2;
                    vector<double> &vyf = (f == 0) ? vy1 : vy2;
                    
                    int Nvf = xf.size();
                    double A = 0.0;
                    for (int i = 0; i < Nvf; i++) {
                        int next = (i + 1) % Nvf;
                        A += xf[i] * yf[next] - xf[next] * yf[i];
                    }
                    A = 0.5 * fabs(A);
                    
                    double L0f = sqrt(4.0 * A * tan(M_PI / Nvf) / Nvf);
                    
                    new_x.push_back(xf);
                    new_y.push_back(yf);
                    new_vx.push_back(vxf);
                    new_vy.push_back(vyf);
                    new_L0.push_back(L0f);
                }
            } else {
                // Keep original - fragments too small
                new_x.push_back(xd);
                new_y.push_back(yd);
                new_vx.push_back(vxd);
                new_vy.push_back(vyd);
                new_L0.push_back(L0);
            }
        } else {
            new_x.push_back(xd);
            new_y.push_back(yd);
            new_vx.push_back(vxd);
            new_vy.push_back(vyd);
            new_L0.push_back(L0);
        }
    }
    
    // Rebuild simulation arrays
    sim.n_droplets = new_x.size();
    sim.n_verts_per_drop.resize(sim.n_droplets);
    sim.L0_array = new_L0;
    
    sim.total_verts = 0;
    for (int d = 0; d < sim.n_droplets; d++) {
        sim.n_verts_per_drop[d] = new_x[d].size();
        sim.total_verts += sim.n_verts_per_drop[d];
    }
    
    // Push apart overlapping daughter droplets
    if (new_x.size() > 1) {
        for (size_t d1 = 0; d1 < new_x.size(); d1++) {
            // Compute centroid of droplet d1
            double cx1 = 0, cy1 = 0;
            for (size_t i = 0; i < new_x[d1].size(); i++) {
                cx1 += new_x[d1][i];
                cy1 += new_y[d1][i];
            }
            cx1 /= new_x[d1].size();
            cy1 /= new_y[d1].size();
            
            for (size_t d2 = d1 + 1; d2 < new_x.size(); d2++) {
                // Compute centroid of droplet d2
                double cx2 = 0, cy2 = 0;
                for (size_t i = 0; i < new_x[d2].size(); i++) {
                    cx2 += new_x[d2][i];
                    cy2 += new_y[d2][i];
                }
                cx2 /= new_x[d2].size();
                cy2 /= new_y[d2].size();
                
                // Check distance between centroids
                double dx = cx2 - cx1;
                double dy = cy2 - cy1;
                double dist = sqrt(dx*dx + dy*dy);
                
                // If centroids are very close, push apart
                double min_sep = 0.5 * D_drops_init;  // Minimum separation
                if (dist < min_sep && dist > 1e-12) {
                    double push = (min_sep - dist) / 2.0;
                    double nx = dx / dist;
                    double ny = dy / dist;
                    
                    // Push d1 away from d2
                    for (size_t i = 0; i < new_x[d1].size(); i++) {
                        new_x[d1][i] -= push * nx;
                        new_y[d1][i] -= push * ny;
                    }
                    // Push d2 away from d1
                    for (size_t i = 0; i < new_x[d2].size(); i++) {
                        new_x[d2][i] += push * nx;
                        new_y[d2][i] += push * ny;
                    }
                }
            }
        }
    }
    
    if (sim.total_verts > 0) {
        sim.x.clear(); sim.y.clear();
        sim.vx.clear(); sim.vy.clear();
        sim.droplet_ids.clear();
        
        sim.drop_starts.resize(sim.n_droplets + 1);
        sim.drop_starts[0] = 0;
        
        for (int d = 0; d < sim.n_droplets; d++) {
            sim.drop_starts[d + 1] = sim.drop_starts[d] + sim.n_verts_per_drop[d];
            
            for (size_t i = 0; i < new_x[d].size(); i++) {
                sim.x.push_back(new_x[d][i]);
                sim.y.push_back(new_y[d][i]);
                sim.vx.push_back(new_vx[d][i]);
                sim.vy.push_back(new_vy[d][i]);
                sim.droplet_ids.push_back(d);
            }
        }
        
        sim.ax.resize(sim.total_verts, 0.0);
        sim.ay.resize(sim.total_verts, 0.0);
        
        compute_per_vertex_constants(sim);
        compute_droplet_constants(sim);
    }
    
    build_neighbor_list(sim);
    compute_accelerations(sim);
}

//------------------------------------------------------------------------------
// HELPER FUNCTIONS FOR EXIT AND OUTPUT
//------------------------------------------------------------------------------

bool all_droplets_passed_matrix(Simulation &sim) {
    if (sim.total_verts == 0) return true;
    
    // Check if the highest (max y) vertex of any droplet is below threshold
    for (int i = 0; i < sim.total_verts; i++) {
        if (sim.y[i] > exit_y_threshold) {
            return false;  // At least one vertex still above threshold
        }
    }
    return true;
}

void save_state_to_history(Simulation &sim) {
    vector<vector<double>> x_frame, y_frame;
    vector<double> L0_frame;
    
    for (int d = 0; d < sim.n_droplets; d++) {
        int s = sim.drop_starts[d];
        int e = sim.drop_starts[d + 1];
        
        vector<double> xd(sim.x.begin() + s, sim.x.begin() + e);
        vector<double> yd(sim.y.begin() + s, sim.y.begin() + e);
        
        x_frame.push_back(xd);
        y_frame.push_back(yd);
        L0_frame.push_back(sim.L0_array[d]);
    }
    
    sim.x_history.push_back(x_frame);
    sim.y_history.push_back(y_frame);
    sim.L0_history.push_back(L0_frame);
}

void write_output_file(Simulation &sim, int index_val) {
    string filename = "droplet_output_" + to_string(index_val) + ".csv";
    ofstream outfile(filename);
    
    if (!outfile.is_open()) {
        cerr << "Error: Could not open output file " << filename << endl;
        return;
    }
    
    // Write obstacles first
    outfile << "# Obstacles" << endl;
    outfile << "# x,y" << endl;
    for (size_t i = 0; i < sim.x_obsts.size(); i++) {
        outfile << sim.x_obsts[i] << "," << sim.y_obsts[i] << endl;
    }
    
    // Write droplet trajectories
    outfile << "# Droplet Trajectories" << endl;
    outfile << "# Format: frame,droplet_id,num_vertices,L0,x1,y1,x2,y2,..." << endl;
    
    for (size_t frame = 0; frame < sim.x_history.size(); frame++) {
        for (size_t d = 0; d < sim.x_history[frame].size(); d++) {
            int nv = sim.x_history[frame][d].size();
            outfile << frame << "," << d << "," << nv << "," << sim.L0_history[frame][d];
            
            for (int v = 0; v < nv; v++) {
                outfile << "," << sim.x_history[frame][d][v] 
                        << "," << sim.y_history[frame][d][v];
            }
            outfile << endl;
        }
    }
    
    outfile.close();
    cout << "Saved trajectory data to: " << filename << endl;
}

//------------------------------------------------------------------------------
// MAIN
//------------------------------------------------------------------------------

int main(int argc, char *argv[]) {
    int index_val = 0;
    if (argc > 1) {
        index_val = atoi(argv[1]);
    }
    
    srand(time(NULL));
    
    auto start_time = chrono::high_resolution_clock::now();
    
    Simulation sim;
    
    cout << "============================================================" << endl;
    cout << "OPTIMIZED DROPLET SIMULATION (C++)" << endl;
    cout << "============================================================" << endl;
    
    // Initialize
    init_obstacles(sim);
    init_droplets(sim);
    compute_per_vertex_constants(sim);
    compute_droplet_constants(sim);
    
    double packing_frac = (0.25 * M_PI * D_obsts * D_obsts * sim.x_obsts.size()) 
                          / (obsts_box_height * obsts_box_width);
    
    cout << "Packing fraction: " << packing_frac << endl;
    cout << "Obstacles: " << sim.x_obsts.size() << endl;
    cout << "Droplets: " << sim.n_droplets << ", Vertices: " << sim.total_verts << endl;
    cout << "--------------------------------------------------" << endl;
    
    // Initial setup
    build_neighbor_list(sim);
    compute_accelerations(sim);
    save_state_to_history(sim);  // Save initial state
    
    bool exited_early = false;
    
    // Main loop
    for (int count = 0; count < max_timesteps; count++) {
        // Velocity Verlet - half step
        for (int i = 0; i < sim.total_verts; i++) {
            sim.vx[i] += 0.5 * dt * sim.ax[i];
            sim.vy[i] += 0.5 * dt * sim.ay[i];
        }
        
        // Position update
        for (int i = 0; i < sim.total_verts; i++) {
            sim.x[i] += dt * sim.vx[i];
            sim.y[i] += dt * sim.vy[i];
        }
        
        // Neighbor list rebuild check
        sim.steps_since_rebuild++;
        bool need_rebuild = (sim.steps_since_rebuild >= verlet_rebuild_freq);
        
        if (!need_rebuild && !sim.x_at_rebuild.empty()) {
            need_rebuild = check_max_displacement(sim);
        }
        
        if (need_rebuild) {
            build_neighbor_list(sim);
        }
        
        // Compute forces
        compute_accelerations(sim);
        
        // Velocity Verlet - complete
        for (int i = 0; i < sim.total_verts; i++) {
            sim.vx[i] += 0.5 * dt * sim.ax[i];
            sim.vy[i] += 0.5 * dt * sim.ay[i];
        }
        
        // Periodic output
        if (count > 0 && count % viz_interval == 0) {
            auto now = chrono::high_resolution_clock::now();
            double elapsed = chrono::duration<double>(now - start_time).count();
            cout << "Step " << count << ": " << elapsed << "s, droplets=" 
                 << sim.n_droplets << endl;
        }
        
        // Save state and breakup check
        if (count % save_interval == 0) {
            save_state_to_history(sim);
            check_breakup(sim);
        }
        
        // Check if droplets passed the obstacle matrix
        if (count % 1000 == 0 && all_droplets_passed_matrix(sim)) {
            cout << "All droplets passed obstacle matrix at step " << count << endl;
            exited_early = true;
            break;
        }
    }
    
    // Save final state if not just saved
    save_state_to_history(sim);
    
    auto end_time = chrono::high_resolution_clock::now();
    double total_time = chrono::duration<double>(end_time - start_time).count();
    
    cout << endl;
    if (exited_early) {
        cout << "Simulation ended: droplets passed matrix" << endl;
    }
    cout << "Done! Total: " << total_time << "s, droplets: " << sim.n_droplets << endl;
    cout << "Frames saved: " << sim.x_history.size() << endl;
    
    // Write output file
    write_output_file(sim, index_val);
    
    return 0;
}
