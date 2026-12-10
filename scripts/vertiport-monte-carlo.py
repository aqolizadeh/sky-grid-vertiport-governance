#!/usr/bin/env python3
"""
Vertiport feeder-loading Monte Carlo simulation and EMS-UTM coordination model.

Accompanying code for:
  "Resolving constraint-orphaning governance risks at electrified urban air mobility hubs"

Capabilities:
  1. Minute-resolution stochastic charging demand under a bimodal commuter
     arrival distribution (08:00 and 18:00 peaks, sigma = 45 min), truncated-normal
     session energy demand [40, 100] kWh, and a two-stage CC/taper charging curve
     (alphaCC = 0.80, gammaTaper = 0.40, etaCh = 0.95).
  2. Paired evaluation of unmanaged FCFS charging vs. EMS-UTM coordinated slot
     deferral (5-min increments up to 30 min, 3% priority/medical flights exempt,
     feeder-headroom threshold at 2,700 kW, protection ceiling at 3,000 kW).
  3. Stationary battery storage benchmark (minimum usable BESS capacity required
     for uncoordinated peak shaving at discharge efficiency etaDis = 0.92).
  4. Multi-seed stability verification (5 independent seeds) and 5 x 3 sensitivity
     sweep across daily flights (Nf) and charger power ratings (Pch).
  5. Optional two-panel diagnostic figure (diurnal profiles and peak distribution).

Usage:
  python vertiport-monte-carlo.py --output-dir ./outputs
  python vertiport-monte-carlo.py --base-only --output-dir ./outputs
  python vertiport-monte-carlo.py --multi-seed --output-dir ./outputs
  python vertiport-monte-carlo.py --base-only --plot --output-dir ./outputs
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import truncnorm


@dataclass(frozen=True)
class VertiportParams:
    """Physical, operational, and control parameters for a single vertiport hub."""

    dailyFlights: int = 500
    chargingShare: float = 0.132
    muMorningMin: float = 480.0
    muEveningMin: float = 1080.0
    sigmaPeakMin: float = 45.0
    energyMeanKWh: float = 70.0
    energyStdKWh: float = 15.0
    energyMinKWh: float = 40.0
    energyMaxKWh: float = 100.0
    standCount: int = 12
    chargerRatingKW: float = 350.0
    auxLoadKW: float = 200.0
    feederLimitKW: float = 3000.0
    emsThresholdKW: float = 2700.0
    alphaCC: float = 0.80
    gammaTaper: float = 0.40
    etaCh: float = 0.95
    etaDis: float = 0.92
    priorityShare: float = 0.03
    maxShiftSteps: int = 6
    shiftStepMin: float = 5.0
    enforceHardCap: bool = True
    replications: int = 1000
    seed: int = 17


def sessionDurationsMin(energyKWh: float, params: VertiportParams) -> Tuple[float, float]:
    """Compute stage-1 constant-power and stage-2 taper durations in minutes."""
    d1 = (params.alphaCC * energyKWh) / (params.etaCh * params.chargerRatingKW) * 60.0
    if params.alphaCC < 1.0:
        d2 = (
            ((1.0 - params.alphaCC) * energyKWh)
            / (params.etaCh * params.gammaTaper * params.chargerRatingKW)
            * 60.0
        )
    else:
        d2 = 0.0
    return d1, d2


def simulateVertiport(params: VertiportParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate R independent 24-hour (1,440-minute) realizations under unmanaged FCFS
    charging and EMS-UTM coordinated slot deferral.

    Returns (unmanagedProfiles, coordinatedProfiles), each shaped (R, 1440) in kW.
    """
    rng = np.random.default_rng(params.seed)
    lowBound = (params.energyMinKWh - params.energyMeanKWh) / params.energyStdKWh
    highBound = (params.energyMaxKWh - params.energyMeanKWh) / params.energyStdKWh
    nSessions = int(round(params.dailyFlights * params.chargingShare))
    taperPowerKW = params.gammaTaper * params.chargerRatingKW

    unmProfiles = np.zeros((params.replications, 1440), dtype=np.float64)
    crdProfiles = np.zeros((params.replications, 1440), dtype=np.float64)

    for rep in range(params.replications):
        nMorning = int(rng.binomial(nSessions, 0.5))
        nEvening = nSessions - nMorning
        tMorning = np.clip(rng.normal(params.muMorningMin, params.sigmaPeakMin, nMorning), 0.0, 1439.0)
        tEvening = np.clip(rng.normal(params.muEveningMin, params.sigmaPeakMin, nEvening), 0.0, 1439.0)
        arrivals = np.sort(np.concatenate([tMorning, tEvening]))

        energies = truncnorm.rvs(
            lowBound,
            highBound,
            loc=params.energyMeanKWh,
            scale=params.energyStdKWh,
            size=nSessions,
            random_state=rng,
        )
        priorityFlags = rng.random(nSessions) < params.priorityShare

        # Unmanaged FCFS charging baseline
        padFreeUnm = np.zeros(params.standCount, dtype=np.float64)
        loadUnm = np.full(1440, params.auxLoadKW, dtype=np.float64)

        for ta, ei in zip(arrivals, energies):
            padIdx = int(np.argmin(padFreeUnm))
            startMin = max(ta, padFreeUnm[padIdx])
            d1, d2 = sessionDurationsMin(float(ei), params)
            padFreeUnm[padIdx] = startMin + d1 + d2

            sIdx = int(np.floor(startMin))
            e1Idx = int(np.floor(startMin + d1))
            e2Idx = int(np.floor(startMin + d1 + d2))
            if sIdx < 1440:
                loadUnm[sIdx:min(e1Idx, 1440)] += params.chargerRatingKW
                if params.alphaCC < 1.0 and e1Idx < 1440:
                    loadUnm[e1Idx:min(e2Idx, 1440)] += taperPowerKW

        unmProfiles[rep] = loadUnm

        # EMS-UTM coordinated scheduling with priority shielding
        padFreeCrd = np.zeros(params.standCount, dtype=np.float64)
        loadCrd = np.full(1440, params.auxLoadKW, dtype=np.float64)

        for ta, ei, isPriority in zip(arrivals, energies, priorityFlags):
            d1, d2 = sessionDurationsMin(float(ei), params)
            padIdx = int(np.argmin(padFreeCrd))
            earliestStart = max(ta, padFreeCrd[padIdx])
            chosenStart = earliestStart

            if not isPriority:
                bestStart = earliestStart
                bestPeak = np.inf
                for step in range(params.maxShiftSteps + 1):
                    candStart = earliestStart + step * params.shiftStepMin
                    sIdx = int(np.floor(candStart))
                    e1Idx = int(np.floor(candStart + d1))
                    e2Idx = int(np.floor(candStart + d1 + d2))
                    if sIdx >= 1440:
                        bestStart = candStart
                        break

                    p1 = (
                        float(np.max(loadCrd[sIdx:min(e1Idx, 1440)] + params.chargerRatingKW))
                        if sIdx < min(e1Idx, 1440)
                        else 0.0
                    )
                    p2 = (
                        float(np.max(loadCrd[e1Idx:min(e2Idx, 1440)] + taperPowerKW))
                        if (params.alphaCC < 1.0 and e1Idx < min(e2Idx, 1440))
                        else 0.0
                    )
                    candPeak = max(p1, p2)
                    if candPeak <= params.emsThresholdKW:
                        bestStart = candStart
                        break
                    if candPeak < bestPeak:
                        bestPeak = candPeak
                        bestStart = candStart
                chosenStart = bestStart

            padFreeCrd[padIdx] = chosenStart + d1 + d2
            sIdx = int(np.floor(chosenStart))
            e1Idx = int(np.floor(chosenStart + d1))
            e2Idx = int(np.floor(chosenStart + d1 + d2))
            if sIdx < 1440:
                loadCrd[sIdx:min(e1Idx, 1440)] += params.chargerRatingKW
                if params.alphaCC < 1.0 and e1Idx < 1440:
                    loadCrd[e1Idx:min(e2Idx, 1440)] += taperPowerKW

        if params.enforceHardCap:
            loadCrd = np.minimum(loadCrd, params.feederLimitKW)
        crdProfiles[rep] = loadCrd

    return unmProfiles, crdProfiles


def computeMinBessKWh(unmProfiles: np.ndarray, params: VertiportParams) -> np.ndarray:
    """
    Evaluate minimum usable stationary battery storage capacity (kWh) per simulated
    day required to shave unmanaged demand below emsThresholdKW (Main Eq. 30).
    """
    excessKW = np.maximum(0.0, unmProfiles - params.emsThresholdKW)
    excessKWhPerMin = excessKW / 60.0
    maxContiguousKWh = np.zeros(unmProfiles.shape[0], dtype=np.float64)

    for rep in range(unmProfiles.shape[0]):
        row = excessKWhPerMin[rep]
        best = 0.0
        running = 0.0
        for val in row:
            if val > 0.0:
                running += val
                if running > best:
                    best = running
            else:
                running = 0.0
        maxContiguousKWh[rep] = best / params.etaDis

    return maxContiguousKWh


def buildProfilesTable(
    unmProfiles: np.ndarray,
    crdProfiles: np.ndarray,
    traceCount: int = 20,
) -> pd.DataFrame:
    """Build the 1,440-row diurnal load summary and sample-trajectory table."""
    minutes = np.arange(1440, dtype=int)
    timeLabels = [f"{m // 60:02d}:{m % 60:02d}" for m in minutes]

    cols: Dict[str, object] = {
        "MinuteOfDay": minutes,
        "TimeHHMM": timeLabels,
        "UnmanagedMeanKW": np.round(unmProfiles.mean(axis=0), 2),
        "UnmanagedP90KW": np.round(np.percentile(unmProfiles, 90, axis=0), 2),
        "CoordinatedMeanKW": np.round(crdProfiles.mean(axis=0), 2),
        "CoordinatedP90KW": np.round(np.percentile(crdProfiles, 90, axis=0), 2),
    }
    for idx in range(min(traceCount, unmProfiles.shape[0])):
        cols[f"UnmanagedRun{idx + 1:02d}KW"] = np.round(unmProfiles[idx], 2)

    return pd.DataFrame(cols)


def buildPeakLoadsTable(
    unmProfiles: np.ndarray,
    crdProfiles: np.ndarray,
    feederLimitKW: float = 3000.0,
) -> pd.DataFrame:
    """Build the R-row daily peak load and overload duration summary table."""
    nReps = unmProfiles.shape[0]
    unmPeak = np.round(unmProfiles.max(axis=1), 2)
    unmOverMin = (unmProfiles > feederLimitKW).sum(axis=1).astype(int)
    unmExceed = (unmPeak > feederLimitKW).astype(int)

    crdPeak = np.round(crdProfiles.max(axis=1), 2)
    crdOverMin = (crdProfiles > feederLimitKW).sum(axis=1).astype(int)
    crdExceed = (crdPeak > feederLimitKW).astype(int)

    return pd.DataFrame(
        {
            "Replication": np.arange(1, nReps + 1, dtype=int),
            "UnmanagedPeakLoadKW": unmPeak,
            "UnmanagedExceedanceFlag": unmExceed,
            "UnmanagedOverloadDurationMin": unmOverMin,
            "CoordinatedPeakLoadKW": crdPeak,
            "CoordinatedExceedanceFlag": crdExceed,
            "CoordinatedOverloadDurationMin": crdOverMin,
            "PeakReductionKW": np.round(unmPeak - crdPeak, 2),
        }
    )


def classifyRiskTier(overloadProb: float) -> str:
    """Classify unmanaged overload exposure into risk tiers (Supplementary Table S10)."""
    if overloadProb < 0.05:
        return "Low"
    if overloadProb < 0.50:
        return "Moderate"
    if overloadProb < 0.90:
        return "High"
    return "Critical"


def runSensitivitySweep(
    baseParams: VertiportParams,
    flightLevels: Tuple[int, ...] = (200, 350, 500, 700, 1000),
    chargerRatings: Tuple[float, ...] = (250.0, 350.0, 500.0),
) -> pd.DataFrame:
    """Run the 5 x 3 Monte Carlo sweep over daily flights and charger ratings."""
    rows: List[Dict[str, object]] = []
    for nf in flightLevels:
        for pch in chargerRatings:
            cfg = VertiportParams(
                dailyFlights=nf,
                chargerRatingKW=pch,
                enforceHardCap=baseParams.enforceHardCap,
                replications=baseParams.replications,
                seed=baseParams.seed,
            )
            unm, crd = simulateVertiport(cfg)
            unmPeak = unm.max(axis=1)
            crdPeak = crd.max(axis=1)
            unmOver = (unm > cfg.feederLimitKW).sum(axis=1)
            crdOver = (crd > cfg.feederLimitKW).sum(axis=1)

            unmProb = float(np.mean(unmPeak > cfg.feederLimitKW))
            crdProb = float(np.mean(crdPeak > cfg.feederLimitKW))
            condMeanOver = float(unmOver[unmOver > 0].mean()) if np.any(unmOver > 0) else 0.0
            nameplateKW = cfg.standCount * pch
            ceilingKW = nameplateKW + cfg.auxLoadKW

            rows.append(
                {
                    "DailyFlightsNf": int(nf),
                    "ChargerRatingKW": round(pch, 1),
                    "StandCount": cfg.standCount,
                    "ChargerNameplateKW": round(nameplateKW, 1),
                    "AuxiliaryLoadKW": round(cfg.auxLoadKW, 1),
                    "ConnectedCeilingKW": round(ceilingKW, 1),
                    "FeederLimitKW": round(cfg.feederLimitKW, 1),
                    "EMSThresholdKW": round(cfg.emsThresholdKW, 1),
                    "Replications": cfg.replications,
                    "UnmanagedOverloadProb": round(unmProb, 3),
                    "UnmanagedExceedanceDays": int(np.sum(unmPeak > cfg.feederLimitKW)),
                    "UnmanagedMeanOverloadMin": round(condMeanOver, 1),
                    "UnmanagedP95OverloadMin": round(float(np.percentile(unmOver, 95)), 1),
                    "UnmanagedP95PeakKW": round(float(np.percentile(unmPeak, 95)), 1),
                    "CoordinatedOverloadProb": round(crdProb, 3),
                    "CoordinatedExceedanceDays": int(np.sum(crdPeak > cfg.feederLimitKW)),
                    "CoordinatedP95OverloadMin": round(float(np.percentile(crdOver, 95)), 1),
                    "CoordinatedP95PeakKW": round(float(np.percentile(crdPeak, 95)), 1),
                    "RiskTier": classifyRiskTier(unmProb),
                    "BaseCaseFlag": int(nf == 500 and pch == 350.0),
                }
            )
    return pd.DataFrame(rows)


def runMultiSeedCheck(
    baseParams: VertiportParams,
    seeds: Tuple[int, ...] = (17, 29, 41, 53, 67),
) -> pd.DataFrame:
    """Verify base-case overload probabilities across five independent RNG seeds."""
    rows: List[Dict[str, object]] = []
    for sd in seeds:
        cfg = VertiportParams(
            enforceHardCap=baseParams.enforceHardCap,
            replications=baseParams.replications,
            seed=sd,
        )
        unm, crd = simulateVertiport(cfg)
        unmPeak = unm.max(axis=1)
        crdPeak = crd.max(axis=1)
        rows.append(
            {
                "Seed": sd,
                "Replications": cfg.replications,
                "UnmanagedOverloadProb": round(float(np.mean(unmPeak > cfg.feederLimitKW)), 3),
                "UnmanagedMeanPeakKW": round(float(unmPeak.mean()), 2),
                "UnmanagedP95PeakKW": round(float(np.percentile(unmPeak, 95)), 2),
                "CoordinatedOverloadProb": round(float(np.mean(crdPeak > cfg.feederLimitKW)), 3),
                "CoordinatedP95PeakKW": round(float(np.percentile(crdPeak, 95)), 2),
            }
        )
    return pd.DataFrame(rows)


def saveDiagnosticFigure(
    profilesDf: pd.DataFrame,
    peaksDf: pd.DataFrame,
    params: VertiportParams,
    outPath: Path,
) -> None:
    """Export a two-panel diagnostic plot of diurnal demand and daily peaks."""
    import matplotlib.pyplot as plt

    hours = profilesDf["MinuteOfDay"].values / 60.0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)

    ax = axes[0]
    ax.plot(hours, profilesDf["UnmanagedMeanKW"], color="#C0392B", lw=1.8, label="Unmanaged mean")
    ax.plot(hours, profilesDf["UnmanagedP90KW"], color="#C0392B", lw=1.1, ls="--", label="Unmanaged P90")
    ax.plot(hours, profilesDf["CoordinatedMeanKW"], color="#1F618D", lw=1.8, label="EMS-UTM mean")
    ax.plot(hours, profilesDf["CoordinatedP90KW"], color="#1F618D", lw=1.1, ls="--", label="EMS-UTM P90")
    ax.axhline(params.feederLimitKW, color="#111111", lw=1.2, ls=":", label=f"Feeder limit ({params.feederLimitKW:.0f} kW)")
    ax.axhline(params.emsThresholdKW, color="#7D3C98", lw=1.0, ls="-.", label=f"EMS threshold ({params.emsThresholdKW:.0f} kW)")
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 3700)
    ax.set_xticks(range(0, 25, 4))
    ax.set_xlabel("Time of day (h)")
    ax.set_ylabel("Total vertiport load (kW)")
    ax.set_title("Base-Case Diurnal Feeder Loading")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    bins = np.arange(1800, 4500, 140)
    ax2.hist(peaksDf["UnmanagedPeakLoadKW"], bins=bins, alpha=0.6, color="#C0392B", label="Unmanaged")
    ax2.hist(peaksDf["CoordinatedPeakLoadKW"], bins=bins, alpha=0.65, color="#1F618D", label="EMS-UTM")
    ax2.axvline(params.feederLimitKW, color="#111111", lw=1.4, ls=":", label="Feeder limit")
    ax2.set_xlabel("Daily peak load (kW)")
    ax2.set_ylabel("Simulated days (count)")
    ax2.set_title("Daily Peak Demand Distribution")
    ax2.legend(fontsize=8, frameon=False, loc="upper right")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(outPath, bbox_inches="tight")
    plt.close(fig)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vertiport feeder-loading Monte Carlo simulation and EMS-UTM coordination model."
    )
    parser.add_argument(
        "--output-dir",
        dest="outputDir",
        type=Path,
        default=Path("."),
        help="Directory for generated CSV and figure outputs (default: current directory).",
    )
    parser.add_argument(
        "--replications",
        type=int,
        default=1000,
        help="Number of daily Monte Carlo replications R (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=17,
        help="Random number generator seed (default: 17).",
    )
    parser.add_argument(
        "--base-only",
        dest="baseOnly",
        action="store_true",
        help="Run only the base case (Nf=500, Pch=350 kW) without the 15-scenario sweep.",
    )
    parser.add_argument(
        "--multi-seed",
        dest="multiSeed",
        action="store_true",
        help="Run a five-seed robustness check on the base-case configuration.",
    )
    parser.add_argument(
        "--no-hard-cap",
        dest="noHardCap",
        action="store_true",
        help="Evaluate pure slot deferral without hard EMS curtailment at the feeder ceiling.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a two-panel diagnostic PNG alongside the CSV outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    args.outputDir.mkdir(parents=True, exist_ok=True)

    baseParams = VertiportParams(
        enforceHardCap=not args.noHardCap,
        replications=args.replications,
        seed=args.seed,
    )
    unm, crd = simulateVertiport(baseParams)

    profilesDf = buildProfilesTable(unm, crd, traceCount=20)
    peaksDf = buildPeakLoadsTable(unm, crd, feederLimitKW=baseParams.feederLimitKW)
    bessKWh = computeMinBessKWh(unm, baseParams)

    profilesPath = args.outputDir / "base-case-profiles.csv"
    peaksPath = args.outputDir / "base-case-peak-loads.csv"
    profilesDf.to_csv(profilesPath, index=False)
    peaksDf.to_csv(peaksPath, index=False)

    unmProb = peaksDf["UnmanagedExceedanceFlag"].mean()
    crdProb = peaksDf["CoordinatedExceedanceFlag"].mean()
    print(f"Base case complete (seed={baseParams.seed}, R={baseParams.replications})")
    print(f"  Profiles:    {profilesPath} ({profilesDf.shape[0]} x {profilesDf.shape[1]})")
    print(f"  Peak loads:  {peaksPath} ({peaksDf.shape[0]} x {peaksDf.shape[1]})")
    print(
        f"  Unmanaged:   pOver={unmProb:.3f}, "
        f"meanPeak={peaksDf['UnmanagedPeakLoadKW'].mean():.2f} kW, "
        f"P95Peak={np.percentile(peaksDf['UnmanagedPeakLoadKW'], 95):.2f} kW"
    )
    print(
        f"  Coordinated: pOver={crdProb:.3f}, "
        f"meanPeak={peaksDf['CoordinatedPeakLoadKW'].mean():.2f} kW, "
        f"P95Peak={np.percentile(peaksDf['CoordinatedPeakLoadKW'], 95):.2f} kW"
    )
    print(
        f"  BESS benchmark (etaDis={baseParams.etaDis:.2f}): "
        f"P95={np.percentile(bessKWh, 95):.1f} kWh, max={bessKWh.max():.1f} kWh"
    )

    if args.multiSeed:
        msDf = runMultiSeedCheck(baseParams)
        msPath = args.outputDir / "multi-seed-verification.csv"
        msDf.to_csv(msPath, index=False)
        print(f"Multi-seed verification saved: {msPath}")

    if not args.baseOnly:
        sweepDf = runSensitivitySweep(baseParams)
        sweepPath = args.outputDir / "sensitivity-sweep-sim.csv"
        sweepDf.to_csv(sweepPath, index=False)
        print(f"Sensitivity sweep saved: {sweepPath} ({sweepDf.shape[0]} scenarios)")

    if args.plot:
        figPath = args.outputDir / "base-case-diagnostics.png"
        saveDiagnosticFigure(profilesDf, peaksDf, baseParams, figPath)
        print(f"Diagnostic plot saved: {figPath}")


if __name__ == "__main__":
    main()
