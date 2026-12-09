from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from threading import Event
import time
from typing import Callable

from core.firefly import FireflyConfig, solve_binary_firefly
from core.knapsack import KnapsackItem, KnapsackProblem, OptimizationResult
from core.local_beam import LocalBeamConfig, solve_local_beam
from core.sa_local_beam import SALocalBeamConfig, solve_sa_local_beam
from core.simulated_annealing import (
    SimulatedAnnealingConfig,
    solve_simulated_annealing,
)
from core.vikor import compute_vikor_compromise
from services.csv_service import (
    ARTIST_BOOST_POINTS,
    TrackRecord,
    extract_primary_artist_groups,
    extract_track_year,
)

OptimizerProgressCallback = Callable[[int, int, str], None]

ALGO_KEYS: tuple[str, ...] = (
    "SA + Local Beam",
    "Binary Firefly Algorithm",
    "Simulated Annealing",
    "Local Beam Search",
)

PARETO_SPECS: tuple[tuple[float, str, str], ...] = (
    (1.00, "Nhạc quen dễ nghe", "Nhạc quen"),
    (0.75, "Thiên về nhạc quen", "Thiên quen"),
    (0.50, "Hài hòa vừa tai", "Hài hòa"),
    (0.25, "Nhiều bài mới lạ", "Thiên lạ"),
    (0.00, "Khám phá nhạc lạ", "Nhạc lạ"),
)


@dataclass
class ParetoPointResult:
    index: int
    lambda_weight: float
    title: str
    short_label: str
    results_by_algo: dict[str, OptimizationResult]
    scores_by_uri: dict[str, float]
    best_algo: str
    hit_avg: float
    gem_avg: float
    hit_total: float
    gem_total: float
    unique_artists: int
    selected_count: int
    total_weight: int
    capacity: int
    is_nondominated: bool = True
    vikor_q: float = 0.0
    is_vikor_compromise: bool = False


@dataclass
class ParetoSuiteResult:
    points: list[ParetoPointResult]
    boosted_uris: set[str]
    hit_by_uri: dict[str, float]
    gem_by_uri: dict[str, float]
    capacity: int
    total_runtime_ms: float
    vikor_compromise_index: int = 0


@dataclass
class EpisodePack:
    episode_number: int
    track_indices: list[int]
    total_value: float
    total_weight: int
    capacity: int

    @property
    def track_count(self) -> int:
        return len(self.track_indices)

    @property
    def utilization_pct(self) -> float:
        return (self.total_weight / self.capacity * 100.0) if self.capacity > 0 else 0.0


@dataclass
class DisjointSeriesResult:
    algorithm: str
    episodes: list[EpisodePack]
    total_tracks_packed: int
    unique_pool_count: int
    min_episode_value: float
    mean_episode_value: float
    total_value: float
    mean_utilization_pct: float
    mean_duration_sec: int
    capacity_per_episode: int
    runtime_ms: float

    @property
    def episode_count(self) -> int:
        return len(self.episodes)


def _compute_dual_objectives(
    tracks: list[TrackRecord],
    popularity_weight: float,
    recency_weight: float,
    target_year: int | None,
    boost_artist_query: str,
) -> tuple[list[float], list[float], set[str]]:
    years = [extract_track_year(tr) for tr in tracks]
    valid_years = [yr for yr in years if yr is not None]
    min_yr = min(valid_years) if valid_years else 0
    max_yr = max(valid_years) if valid_years else 0
    yr_span = max_yr - min_yr

    primary_artists = [
        (tr.artists.split(",")[0].strip().lower() or "unknown") for tr in tracks
    ]
    artist_counts = Counter(primary_artists)

    boost_terms = [
        t.strip().lower() for t in boost_artist_query.split(",") if t.strip()
    ]
    pop_w = max(0.0, float(popularity_weight))
    rec_w = max(0.0, float(recency_weight))
    w_sum = pop_w + rec_w

    hit_vals: list[float] = []
    gem_vals: list[float] = []
    boosted_uris: set[str] = set()

    for tr, yr, prim_artist in zip(tracks, years, primary_artists):
        pop = float(tr.popularity)
        if target_year is not None and valid_years:
            if yr is None:
                yr_score = 50.0
            elif yr_span > 0:
                yr_score = (
                    1.0 - min(1.0, abs(yr - int(target_year)) / float(yr_span))
                ) * 100.0
            else:
                yr_score = 100.0
        else:
            yr_score = 60.0

        if w_sum > 1e-6:
            hit_base = (pop_w * pop + rec_w * yr_score) / w_sum
        else:
            hit_base = pop

        # Discovery / Hidden Gems score: rewards non-overplayed tracks & rare artists
        effective_pop = pop if pop > 0 else 48.0
        underrated_score = max(8.0, 100.0 - 0.78 * effective_pop)
        freq = max(1, artist_counts[prim_artist])
        rarity_bonus = 100.0 / math.sqrt(float(freq))
        gem_base = 0.52 * underrated_score + 0.30 * rarity_bonus + 0.18 * yr_score

        artists_lower = tr.artists.lower()
        is_boosted = bool(
            boost_terms and any(term in artists_lower for term in boost_terms)
        )
        if is_boosted:
            boosted_uris.add(tr.track_uri)

        boost_add = ARTIST_BOOST_POINTS if is_boosted else 0.0
        hit_vals.append(round(max(1.0, hit_base + boost_add), 2))
        gem_vals.append(round(max(1.0, gem_base + boost_add * 0.6), 2))

    return hit_vals, gem_vals, boosted_uris


def _run_single_solver(
    algo_name: str,
    problem: KnapsackProblem,
    scale_divisor: float,
    seed: int,
    cancel_event: Event | None,
) -> OptimizationResult:
    div = max(1.0, float(scale_divisor))
    if algo_name == "SA + Local Beam":
        hyb_iters = max(18, min(180, int(round(160 / div))))
        hyb_w = 6 if div <= 1.8 else (4 if div <= 4.0 else 3)
        return solve_sa_local_beam(
            problem,
            SALocalBeamConfig(
                beam_width=hyb_w,
                max_iterations=hyb_iters,
                initial_temp=800.0,
                cooling_rate=0.982,
                sa_steps_per_beam=4 if div <= 2.5 else 2,
                stagnation_limit=max(4, min(14, hyb_iters // 3)),
                seed=seed,
            ),
            cancel_event=cancel_event,
        )
    if algo_name == "Simulated Annealing":
        sa_iters = max(90, min(800, int(round(750 / div))))
        return solve_simulated_annealing(
            problem,
            SimulatedAnnealingConfig(
                initial_temp=1000.0,
                cooling_rate=0.991,
                max_iterations=sa_iters,
                seed=seed,
            ),
            cancel_event=cancel_event,
        )
    if algo_name == "Local Beam Search":
        beam_iters = max(14, min(180, int(round(160 / div))))
        beam_w = 6 if div <= 1.8 else (4 if div <= 4.0 else 3)
        return solve_local_beam(
            problem,
            LocalBeamConfig(
                beam_width=beam_w,
                max_iterations=beam_iters,
                stagnation_limit=max(4, min(14, beam_iters // 3)),
                seed=seed,
            ),
            cancel_event=cancel_event,
        )
    fa_iters = max(10, min(100, int(round(95 / div))))
    fa_pop = 16 if div <= 1.8 else (10 if div <= 3.5 else 6)
    return solve_binary_firefly(
        problem,
        FireflyConfig(
            population_size=fa_pop,
            max_iterations=fa_iters,
            beta0=1.0,
            gamma=0.5,
            alpha=0.25,
            seed=seed,
        ),
        cancel_event=cancel_event,
    )


def solve_pareto_knapsack(
    tracks: list[TrackRecord],
    target_minutes: int,
    popularity_weight: float,
    recency_weight: float,
    target_year: int | None,
    boost_artist_query: str = "",
    dataset_label: str = "Spotify Playlist",
    artist_diversity_decay: float = 1.0,
    max_tracks_per_artist: int | None = None,
    progress_callback: OptimizerProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> ParetoSuiteResult:
    t0 = time.perf_counter()
    capacity_sec = max(60, int(target_minutes) * 60)

    # Deduplicate identical URIs so one playlist never packs duplicate copies
    seen_uris: set[str] = set()
    unique_tracks: list[TrackRecord] = []
    for tr in tracks:
        if tr.track_uri not in seen_uris:
            seen_uris.add(tr.track_uri)
            unique_tracks.append(tr)

    hit_vals, gem_vals, boosted_uris = _compute_dual_objectives(
        unique_tracks,
        popularity_weight=popularity_weight,
        recency_weight=recency_weight,
        target_year=target_year,
        boost_artist_query=boost_artist_query,
    )
    hit_by_uri = {tr.track_uri: h for tr, h in zip(unique_tracks, hit_vals)}
    gem_by_uri = {tr.track_uri: g for tr, g in zip(unique_tracks, gem_vals)}

    n_tracks = len(unique_tracks)
    size_scale = 1.75 * max(1.0, math.sqrt(n_tracks / 450.0))
    use_nonlinear = (
        float(artist_diversity_decay) < 1.0 - 1e-9
        or max_tracks_per_artist is not None
    )
    group_ids = extract_primary_artist_groups(unique_tracks) if use_nonlinear else None

    total_steps = len(PARETO_SPECS) * len(ALGO_KEYS)
    step_done = 0
    points: list[ParetoPointResult] = []

    for p_idx, (lam, title, short_lbl) in enumerate(PARETO_SPECS):
        if cancel_event is not None and cancel_event.is_set():
            break

        items: list[KnapsackItem] = []
        scores_by_uri: dict[str, float] = {}
        for idx, (tr, h_v, g_v) in enumerate(zip(unique_tracks, hit_vals, gem_vals)):
            blended = round(max(1.0, lam * h_v + (1.0 - lam) * g_v), 2)
            scores_by_uri[tr.track_uri] = blended
            items.append(
                KnapsackItem(
                    id=f"{tr.track_uri}#{idx}",
                    name=f"{tr.name} — {tr.artists}",
                    weight=tr.duration_sec,
                    value=blended,
                )
            )

        problem = KnapsackProblem(
            items=items,
            capacity=capacity_sec,
            name=f"{dataset_label} · Pareto λ={lam:.2f}",
            group_ids=group_ids,
            group_decay=float(artist_diversity_decay),
            max_per_group=max_tracks_per_artist,
        )

        results_by_algo: dict[str, OptimizationResult] = {}
        for algo_name in ALGO_KEYS:
            if cancel_event is not None and cancel_event.is_set():
                break
            if progress_callback is not None:
                progress_callback(step_done, total_steps, algo_name)
            results_by_algo[algo_name] = _run_single_solver(
                algo_name,
                problem,
                scale_divisor=size_scale,
                seed=42 + p_idx * 17,
                cancel_event=cancel_event,
            )
            step_done += 1
            if progress_callback is not None:
                progress_callback(step_done, total_steps, algo_name)

        if not results_by_algo:
            break

        best_algo = max(
            results_by_algo.keys(),
            key=lambda k: (
                round(results_by_algo[k].best_value, 4),
                -results_by_algo[k].runtime_ms,
            ),
        )
        best_res = results_by_algo[best_algo]
        chosen_idx = [
            i for i, bit in enumerate(best_res.best_solution) if bit and i < n_tracks
        ]
        cnt = max(1, len(chosen_idx))
        h_tot = sum(hit_vals[i] for i in chosen_idx)
        g_tot = sum(gem_vals[i] for i in chosen_idx)
        uniq_art = len(
            {
                unique_tracks[i].artists.split(",")[0].strip().lower()
                for i in chosen_idx
            }
        )

        points.append(
            ParetoPointResult(
                index=p_idx,
                lambda_weight=lam,
                title=title,
                short_label=short_lbl,
                results_by_algo=results_by_algo,
                scores_by_uri=scores_by_uri,
                best_algo=best_algo,
                hit_avg=round(h_tot / cnt, 1),
                gem_avg=round(g_tot / cnt, 1),
                hit_total=round(h_tot, 1),
                gem_total=round(g_tot, 1),
                unique_artists=uniq_art,
                selected_count=len(chosen_idx),
                total_weight=best_res.total_weight,
                capacity=capacity_sec,
            )
        )

    # Mark true Pareto non-dominated points on (hit_total, gem_total)
    for i, pt in enumerate(points):
        dominated = False
        for j, other in enumerate(points):
            if i == j:
                continue
            if (
                other.hit_total >= pt.hit_total
                and other.gem_total >= pt.gem_total
                and (
                    other.hit_total > pt.hit_total
                    or other.gem_total > pt.gem_total
                )
            ):
                dominated = True
                break
        pt.is_nondominated = not dominated

    # Định vị phương án thỏa hiệp đa tiêu chí tối ưu bằng chỉ số VIKOR (L1 Utility + L_inf Regret)
    vikor_idx = 0
    if points:
        eligible = [i for i, pt in enumerate(points) if pt.is_nondominated] or list(
            range(len(points))
        )
        vikor_sub = compute_vikor_compromise(
            decision_matrix=[
                [
                    points[i].hit_total,
                    points[i].gem_total,
                    float(points[i].unique_artists),
                ]
                for i in eligible
            ],
            weights=[0.45, 0.45, 0.10],
            maximize_flags=[True, True, True],
            v_consensus=0.5,
        )
        full_vikor = compute_vikor_compromise(
            decision_matrix=[
                [pt.hit_total, pt.gem_total, float(pt.unique_artists)]
                for pt in points
            ],
            weights=[0.45, 0.45, 0.10],
            maximize_flags=[True, True, True],
            v_consensus=0.5,
        )
        for i, pt in enumerate(points):
            pt.vikor_q = round(full_vikor.q_values[i], 4)
        vikor_idx = eligible[vikor_sub.compromise_index]
        points[vikor_idx].is_vikor_compromise = True

    return ParetoSuiteResult(
        points=points,
        boosted_uris=boosted_uris,
        hit_by_uri=hit_by_uri,
        gem_by_uri=gem_by_uri,
        capacity=capacity_sec,
        total_runtime_ms=(time.perf_counter() - t0) * 1000.0,
        vikor_compromise_index=vikor_idx,
    )


def _rebalance_disjoint_episodes(
    episodes: list[list[int]],
    unused: list[int],
    weights: list[int],
    values: list[float],
    capacity: int,
    min_fill_sec: int,
) -> list[EpisodePack]:
    """Max-Min Fairness Local Search across K disjoint episodes (0% track overlap)."""
    if not episodes:
        return []

    ep_lists = [list(ep) for ep in episodes]
    ep_weights = [sum(weights[i] for i in ep) for ep in ep_lists]
    ep_values = [sum(values[i] for i in ep) for ep in ep_lists]
    free_set = set(unused)

    # Phase A: Try inserting leftover unused tracks into episodes with slack
    if free_set:
        sorted_free = sorted(
            free_set, key=lambda idx: (values[idx] / max(1, weights[idx]), values[idx]), reverse=True
        )
        # Fill weakest episodes first
        ep_order = sorted(range(len(ep_lists)), key=lambda k: ep_values[k])
        for k in ep_order:
            for u_idx in list(sorted_free):
                if u_idx in free_set and ep_weights[k] + weights[u_idx] <= capacity:
                    ep_lists[k].append(u_idx)
                    ep_weights[k] += weights[u_idx]
                    ep_values[k] += values[u_idx]
                    free_set.remove(u_idx)

    # Phase B: Max-Min Fairness 1-for-1 swaps between richest & poorest episodes
    if len(ep_lists) >= 2:
        max_rounds = min(450, 35 * len(ep_lists))
        for _ in range(max_rounds):
            k_min = min(range(len(ep_lists)), key=lambda k: ep_values[k])
            k_max = max(range(len(ep_lists)), key=lambda k: ep_values[k])
            gap = ep_values[k_max] - ep_values[k_min]
            if k_min == k_max or gap <= 4.0:
                break

            best_swap: tuple[float, int, int] | None = None
            floor_target = ep_values[k_min]
            min_cur_floor = min(min_fill_sec, ep_weights[k_min])
            max_cur_floor = min(min_fill_sec, ep_weights[k_max])
            for pos_hi, i_hi in enumerate(ep_lists[k_max]):
                v_hi = values[i_hi]
                w_hi = weights[i_hi]
                for pos_lo, i_lo in enumerate(ep_lists[k_min]):
                    dv = v_hi - values[i_lo]
                    if dv <= 0.5 or dv >= gap - 0.5:
                        continue
                    new_w_max = ep_weights[k_max] - w_hi + weights[i_lo]
                    new_w_min = ep_weights[k_min] - weights[i_lo] + w_hi
                    if (
                        max_cur_floor <= new_w_max <= capacity
                        and min_cur_floor <= new_w_min <= capacity
                    ):
                        new_floor = min(ep_values[k_min] + dv, ep_values[k_max] - dv)
                        gain = new_floor - floor_target
                        if gain > 0.2 and (best_swap is None or gain > best_swap[0]):
                            best_swap = (gain, pos_hi, pos_lo)

            if best_swap is None:
                break
            _, pos_hi, pos_lo = best_swap
            i_hi = ep_lists[k_max][pos_hi]
            i_lo = ep_lists[k_min][pos_lo]
            ep_lists[k_max][pos_hi] = i_lo
            ep_lists[k_min][pos_lo] = i_hi
            dw = weights[i_hi] - weights[i_lo]
            dv = values[i_hi] - values[i_lo]
            ep_weights[k_max] -= dw
            ep_weights[k_min] += dw
            ep_values[k_max] -= dv
            ep_values[k_min] += dv

    # Phase C: Upgrade items in weaker episodes using better single items from free_set
    if free_set:
        for k in sorted(range(len(ep_lists)), key=lambda x: ep_values[x]):
            for pos, cur_idx in enumerate(ep_lists[k]):
                best_u = -1
                best_dv = 0.0
                for u_idx in free_set:
                    dv = values[u_idx] - values[cur_idx]
                    nw = ep_weights[k] - weights[cur_idx] + weights[u_idx]
                    if dv > best_dv and min_fill_sec <= nw <= capacity:
                        best_dv = dv
                        best_u = u_idx
                if best_u != -1:
                    free_set.remove(best_u)
                    free_set.add(cur_idx)
                    ep_weights[k] = ep_weights[k] - weights[cur_idx] + weights[best_u]
                    ep_values[k] += best_dv
                    ep_lists[k][pos] = best_u

    packs: list[EpisodePack] = []
    for idx, (ep, val, wt) in enumerate(zip(ep_lists, ep_values, ep_weights), start=1):
        ep_sorted = sorted(ep, key=lambda i: values[i], reverse=True)
        packs.append(
            EpisodePack(
                episode_number=idx,
                track_indices=ep_sorted,
                total_value=round(val, 2),
                total_weight=int(wt),
                capacity=capacity,
            )
        )
    return packs


def solve_max_disjoint_episodes(
    tracks: list[TrackRecord],
    base_problem: KnapsackProblem,
    progress_callback: OptimizerProgressCallback | None = None,
    cancel_event: Event | None = None,
) -> dict[str, DisjointSeriesResult]:
    """Pack the MAXIMUM possible number of disjoint episodes for each of the 3 algorithms."""
    capacity = base_problem.capacity
    # Deduplicate by URI while preserving index mapping into `tracks`
    seen_uris: set[str] = set()
    eligible_indices: list[int] = []
    for idx, tr in enumerate(tracks):
        if tr.track_uri not in seen_uris and base_problem.weights[idx] <= capacity:
            seen_uris.add(tr.track_uri)
            eligible_indices.append(idx)

    total_elig_sec = sum(base_problem.weights[i] for i in eligible_indices)
    min_fill_sec = min(capacity, int(capacity * 0.78))
    est_k = max(1, total_elig_sec // max(1, int(capacity * 0.94)))
    scale_div = max(1.3, math.sqrt(float(est_k)) * math.sqrt(max(1.0, len(eligible_indices) / 400.0)))

    series_by_algo: dict[str, DisjointSeriesResult] = {}
    total_algos = len(ALGO_KEYS)

    for a_idx, algo_name in enumerate(ALGO_KEYS):
        if cancel_event is not None and cancel_event.is_set():
            break
        if progress_callback is not None:
            progress_callback(a_idx, total_algos, algo_name)

        t_start = time.perf_counter()

        # Special case: entire eligible library fits inside a single episode
        if total_elig_sec <= capacity:
            wt = total_elig_sec
            val = sum(base_problem.values[i] for i in eligible_indices)
            ordered = sorted(
                eligible_indices, key=lambda i: base_problem.values[i], reverse=True
            )
            ep_packs = (
                [
                    EpisodePack(
                        episode_number=1,
                        track_indices=ordered,
                        total_value=round(val, 2),
                        total_weight=wt,
                        capacity=capacity,
                    )
                ]
                if ordered
                else []
            )
        else:
            remaining = list(eligible_indices)
            raw_episodes: list[list[int]] = []
            ep_seed = 42

            while remaining:
                if cancel_event is not None and cancel_event.is_set():
                    break
                rem_sec = sum(base_problem.weights[i] for i in remaining)
                if rem_sec < min_fill_sec:
                    break

                if rem_sec <= capacity:
                    raw_episodes.append(list(remaining))
                    remaining.clear()
                    break

                # Add tiny duration-packing tie-breaker so each episode packs tight (~99% W),
                # leaving maximum room to form additional disjoint episodes!
                sub_items = [
                    KnapsackItem(
                        id=base_problem.items[orig_i].id,
                        name=base_problem.items[orig_i].name,
                        weight=base_problem.weights[orig_i],
                        value=base_problem.values[orig_i]
                        + 0.035 * base_problem.weights[orig_i],
                    )
                    for orig_i in remaining
                ]
                sub_prob = KnapsackProblem(
                    items=sub_items,
                    capacity=capacity,
                    name=f"Episode {len(raw_episodes) + 1}",
                )
                sub_res = _run_single_solver(
                    algo_name,
                    sub_prob,
                    scale_divisor=scale_div,
                    seed=ep_seed,
                    cancel_event=cancel_event,
                )
                ep_seed += 31

                picked_local = [
                    loc_i
                    for loc_i, bit in enumerate(sub_res.best_solution)
                    if bit and loc_i < len(remaining)
                ]
                # Ensure tight packing via greedy refill if solver left slack (e.g. SA on large N)
                picked_wt = sum(sub_prob.weights[loc_i] for loc_i in picked_local)
                if picked_wt < min_fill_sec:
                    repaired_bits, _, repaired_wt = sub_prob.greedy_repair(
                        sub_res.best_solution, refill=True
                    )
                    if repaired_wt >= min_fill_sec:
                        picked_local = [
                            loc_i
                            for loc_i, bit in enumerate(repaired_bits)
                            if bit and loc_i < len(remaining)
                        ]
                        picked_wt = repaired_wt

                if not picked_local or picked_wt < min_fill_sec:
                    break

                picked_set = set(picked_local)
                raw_episodes.append([remaining[loc_i] for loc_i in picked_local])
                remaining = [
                    orig_i
                    for loc_i, orig_i in enumerate(remaining)
                    if loc_i not in picked_set
                ]

            ep_packs = _rebalance_disjoint_episodes(
                episodes=raw_episodes,
                unused=remaining,
                weights=base_problem.weights,
                values=base_problem.values,
                capacity=capacity,
                min_fill_sec=min_fill_sec,
            )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        packed_tracks = sum(ep.track_count for ep in ep_packs)
        tot_val = sum(ep.total_value for ep in ep_packs)
        min_val = min((ep.total_value for ep in ep_packs), default=0.0)
        mean_val = (tot_val / len(ep_packs)) if ep_packs else 0.0
        mean_util = (
            sum(ep.utilization_pct for ep in ep_packs) / len(ep_packs)
            if ep_packs
            else 0.0
        )
        mean_sec = (
            int(round(sum(ep.total_weight for ep in ep_packs) / len(ep_packs)))
            if ep_packs
            else 0
        )

        series_by_algo[algo_name] = DisjointSeriesResult(
            algorithm=algo_name,
            episodes=ep_packs,
            total_tracks_packed=packed_tracks,
            unique_pool_count=len(eligible_indices),
            min_episode_value=round(min_val, 2),
            mean_episode_value=round(mean_val, 2),
            total_value=round(tot_val, 2),
            mean_utilization_pct=round(mean_util, 2),
            mean_duration_sec=mean_sec,
            capacity_per_episode=capacity,
            runtime_ms=elapsed_ms,
        )

        if progress_callback is not None:
            progress_callback(a_idx + 1, total_algos, algo_name)

    return series_by_algo
