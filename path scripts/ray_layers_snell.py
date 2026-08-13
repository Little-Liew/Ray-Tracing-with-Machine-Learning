#!/usr/bin/env python3
"""
Trace a single ray through a sequence of vertical glass layers (parallel slab faces).
Each interior layer increases in refractive index up to n=3.0, then the ray exits to air (n=1).

This version includes defensive checks (assertions) to prevent the index-out-of-bounds
error and prints helpful debug info.

Run:
  pip install numpy matplotlib
  python ray_layers_snell.py
"""

import numpy as np
import matplotlib.pyplot as plt

def deg(x): return np.degrees(x)
def rad(x): return np.radians(x)

def unit(v):
    v = np.array(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length vector passed to unit()")
    return v / n

def refract_vertical_interface(T_in, n1, n2):
    """
    T_in: unit incoming direction [Tx, Ty] pointing forward (Tx>0)
    Vertical interface (normal along +x for left->right).
    Uses Snell: n1 * sin(theta1) = n2 * sin(theta2)
    For a vertical interface, sin(theta) = Ty (signed).
    Preserve sign of Ty.
    Returns unit outgoing direction (Tx>0 when refracted forward) or reflected direction
    if total internal reflection occurs.
    """
    Tx, Ty = T_in
    sin1 = Ty
    ratio = (n1 / n2) * sin1
    if abs(ratio) > 1.0:
        # total internal reflection -> reflect across normal (x flips sign)
        return unit([-Tx, Ty])
    sin2 = ratio
    cos2 = np.sqrt(max(0.0, 1.0 - sin2**2))
    Tx_out = np.sign(Tx) * cos2
    Ty_out = sin2
    return unit([Tx_out, Ty_out])

def trace_through_layers(x_interfaces, n_layers, r0, T0, exit_extend=3.0):
    """
    Trace from starting point r0 along direction T0 through regions defined by n_layers.
    x_interfaces must have length == len(n_layers) + 1 (one boundary per region edge).
    Returns list of (start, end) segments (in world coords) and final outgoing unit direction.
    """
    # Defensive check
    if len(x_interfaces) != len(n_layers) + 1:
        raise ValueError(f"x_interfaces length ({len(x_interfaces)}) must equal len(n_layers)+1 ({len(n_layers)+1})")

    segments = []
    pos = np.array(r0, dtype=float)
    T = unit(T0)

    # iterate interfaces between consecutive regions:
    # there are len(n_layers) regions -> len(n_layers)-1 internal interfaces to cross
    for i in range(len(n_layers) - 1):
        x_boundary = x_interfaces[i+1]
        if T[0] == 0:
            t = np.inf
        else:
            t = (x_boundary - pos[0]) / T[0]
        # If t is negative, intersection is "behind" the ray origin (numerical or geometry issue)
        if t <= 0:
            # still append a zero-length segment for diagnostics, then continue
            inter = pos.copy()
        else:
            inter = pos + t * T
        segments.append((pos.copy(), inter.copy()))
        # apply Snell at interface between region i and i+1
        n1 = n_layers[i]
        n2 = n_layers[i+1]
        T = refract_vertical_interface(T, n1, n2)
        # advance a tiny step into the next region to avoid re-hitting the same boundary
        pos = inter + 1e-12 * T

    # extend exit segment so outgoing ray is visible on plot
    segments.append((pos.copy(), pos + T * exit_extend))
    return segments, T

def main():
    # Geometry parameters
    left_bound = -1.0
    right_bound = 5.0
    n_blocks_inside = 12           # number of interior glass layers (monotonic increase to n=3)
    start_air_distance = 2.0       # how far (in x) the source starts left of the slab
    exit_extend = 4.0              # how far to draw the outgoing ray after the slab

    # Build interface positions:
    # we want regions: [left air] + n_blocks_inside interior + [right air]
    # so number of regions = n_blocks_inside + 2
    # number of interface points = number_of_regions + 1 = n_blocks_inside + 3
    x_interfaces = np.linspace(left_bound, right_bound, n_blocks_inside + 3)

    # Regions are the intervals between consecutive interface x values
    n_regions = len(x_interfaces) - 1
    n_layers = np.ones(n_regions) * 1.0  # default to air

    # interior refractive indices increase monotonically from ~1.1 to 3.0
    interior_ns = np.linspace(1.1, 3.0, n_blocks_inside)
    n_layers[1:1 + n_blocks_inside] = interior_ns

    # Sanity print / assertion
    assert len(x_interfaces) == len(n_layers) + 1, \
        f"len(x_interfaces) ({len(x_interfaces)}) must equal len(n_layers)+1 ({len(n_layers)+1})"
    print(f"[debug] len(x_interfaces) = {len(x_interfaces)}, len(n_layers) = {len(n_layers)}")

    # Ray start in air some distance left of first interface
    r0 = np.array([x_interfaces[0] - start_air_distance, 0.0])
    theta0_deg = 45.0
    T0 = unit([np.cos(rad(theta0_deg)), np.sin(rad(theta0_deg))])

    # Perform trace
    segments, T_out = trace_through_layers(x_interfaces, n_layers, r0, T0, exit_extend=exit_extend)

    # Incident & exit angles (measured relative to +x axis)
    theta_in = np.arctan2(T0[1], T0[0])
    theta_out = np.arctan2(T_out[1], T_out[0])
    print(f"Incident angle (deg) = {deg(theta_in):.6f}")
    print(f"Exit angle     (deg) = {deg(theta_out):.6f}")
    print(f"Difference     (deg) = {deg(theta_out - theta_in):.6e}")

    # Distance in air from source to first interface crossing
    if len(segments) > 0:
        first_cross = segments[0][1]
        air_distance = np.linalg.norm(first_cross - r0)
        print(f"Ray start x = {r0[0]:.6f}, first interface x = {first_cross[0]:.6f}, air distance = {air_distance:.6f}")

    # Lateral shift: compare entry y and exit y (entry = first crossing into slab, exit = last crossing out)
    if len(segments) >= 2:
        entry_point = segments[0][1]          # endpoint of first segment = first crossing
        exit_point = segments[-2][1] if len(segments) >= 2 else segments[-1][1]
        lateral_shift = exit_point[1] - entry_point[1]
        print(f"Entry y = {entry_point[1]:.6f}, Exit y = {exit_point[1]:.6f}, Lateral shift = {lateral_shift:.6f}")

    # Prepare autoscaled plot bounds from all segment endpoints
    all_x = []
    all_y = []
    for a, b in segments:
        all_x.extend([a[0], b[0]])
        all_y.extend([a[1], b[1]])
    all_x = np.array(all_x)
    all_y = np.array(all_y)
    x_span = all_x.max() - all_x.min()
    y_span = all_y.max() - all_y.min()
    pad_x = max(0.2, 0.12 * x_span)
    pad_y = max(0.2, 0.12 * y_span)

    # Plot ray path (left) and piecewise n(x) (right)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # left: ray segments and interface lines
    for seg in segments:
        a, b = seg
        ax1.plot([a[0], b[0]], [a[1], b[1]], '-k', lw=0.9)
        ax1.plot(a[0], a[1], 'ko', ms=3)
    for x in x_interfaces:
        ax1.axvline(x, color='gray', lw=0.6, alpha=0.6)
    # mark the source
    ax1.scatter([r0[0]], [r0[1]], marker='*', color='red', s=80, zorder=10, label='source')
    ax1.set_xlim(all_x.min() - pad_x, all_x.max() + pad_x)
    ax1.set_ylim(all_y.min() - pad_y, all_y.max() + pad_y)
    ax1.set_aspect('equal', 'box')
    ax1.set_title('Ray through monotonic increasing layered slab')
    ax1.set_xlabel('x'); ax1.set_ylabel('y')
    ax1.legend(loc='upper left')

    # right: piecewise constant refractive index vs x
    xs = []
    ns = []
    for i in range(len(n_layers)):
        xs.extend([x_interfaces[i], x_interfaces[i+1]])
        ns.extend([n_layers[i], n_layers[i]])
    ax2.plot(xs, ns, '-o', ms=4)
    ax2.set_xlim(all_x.min() - pad_x, all_x.max() + pad_x)
    ax2.set_ylim(0.9, max(n_layers) + 0.2)
    ax2.set_xlabel('x'); ax2.set_ylabel('n')
    ax2.set_title('Refractive index profile (monotonic increase inside slab)')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
