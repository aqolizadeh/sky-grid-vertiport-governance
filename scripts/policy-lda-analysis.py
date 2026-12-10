#!/usr/bin/env python3
"""
Cross-sector policy topic modeling and institutional polarization diagnostics.

Accompanying code for:
  "Resolving constraint-orphaning governance risks at electrified urban air mobility hubs"

Capabilities:
  1. Bilingual preprocessing and vocabulary harmonization for raw Chinese and
     English statutory texts using bilingual-domain-glossary.csv (with jieba
     custom compound registration when installed, plus a pure-Python fallback).
  2. Cross-file integrity verification across document-term-matrix.csv,
     document-topic-distributions.csv, topic-word-distributions.csv, and
     bilingual-domain-glossary.csv.
  3. Variational Bayes Latent Dirichlet Allocation (K = 10, seed = 42) using
     gensim (when installed) or scikit-learn, paired with lexicon-based topic
     classification (ZE, ZU, Excluded) and coherence evaluation (UMass, NPMI,
     and Cv when gensim is available).
  4. Dual-threshold integrated-zone diagnostics across theta in
     {0.10, 0.20, 0.25, 0.30, 0.40, 0.50} (Table 2 and Supplementary Table S11).
  5. Robustness checks (Supplementary Note S3 and Table S11):
       - Reassigning borderline Topics 2, 7, and 8 to ZE, ZU, or both
       - Varying the lexicon-majority rule (2, 3, or 4 top-10 tokens)
       - Evaluating topic counts K in {5, 8, 10, 12, 15, 20}
       - Auditing clause-level safety-constraint coverage (SC1-SC5)
  6. Optional two-panel institutional polarization diagnostic figure (Fig. 5).

Usage:
  python policy-lda-analysis.py --data-dir . --output-dir ./lda-outputs
  python policy-lda-analysis.py --data-dir . --output-dir ./lda-outputs --run-k-sweep
  python policy-lda-analysis.py --data-dir . --output-dir ./lda-outputs --plot
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation


@dataclass(frozen=True)
class LdaConfig:
    """Hyperparameters and diagnostic thresholds for policy corpus LDA."""

    numTopics: int = 10
    docTopicPrior: float = 0.50
    topicWordPrior: float = 0.01
    maxIter: int = 250
    randomSeed: int = 42
    topWords: int = 10
    minLexiconHits: int = 3
    minActiveTopicMass: float = 0.05
    primaryTheta: float = 0.30
    thetaGrid: Tuple[float, ...] = (0.10, 0.20, 0.25, 0.30, 0.40, 0.50)
    kSweepGrid: Tuple[int, ...] = (5, 8, 10, 12, 15, 20)
    majorityRuleGrid: Tuple[int, ...] = (2, 3, 4)
    zeTopicIds: Tuple[int, ...] = (1, 4)
    zuTopicIds: Tuple[int, ...] = (0, 5, 9)
    borderlineTopicIds: Tuple[int, ...] = (2, 7, 8)


def preprocessBilingualTexts(
    rawTexts: Sequence[str],
    languages: Sequence[str],
    glossaryDf: pd.DataFrame,
    minDocFreq: int = 2,
    maxDocFreqRatio: float = 0.85,
) -> Tuple[np.ndarray, List[str]]:
    """
    Tokenize and harmonize raw Chinese and English policy texts into a canonical
    English-keyed document-term matrix using bilingual-domain-glossary.csv.
    """
    try:
        import jieba  # type: ignore
        hasJieba = True
    except ImportError:
        jieba = None
        hasJieba = False

    aliasToCanonical: Dict[str, str] = {}
    for rowIdx, row in glossaryDf.iterrows():
        canon = str(row["TermEN"]).strip().lower()
        aliasToCanonical[canon] = canon
        aliasToCanonical[canon.replace("-", " ")] = canon
        aliases = str(row["TermZHAliases"]).split("|")
        for alias in aliases:
            cleaned = alias.strip()
            if cleaned:
                aliasToCanonical[cleaned] = canon
                if hasJieba and int(row.get("JiebaCustomCompound", 0)) == 1:
                    jieba.add_word(cleaned)

    vocab = sorted(glossaryDf["TermEN"].astype(str).str.strip().str.lower().unique())
    termToCol = {term: idx for idx, term in enumerate(vocab)}
    dtm = np.zeros((len(rawTexts), len(vocab)), dtype=int)

    zhAliasesSorted = sorted(
        [key for key in aliasToCanonical if any("\u4e00" <= ch <= "\u9fff" for ch in key)],
        key=len,
        reverse=True,
    )

    enPatterns: Dict[str, re.Pattern] = {}
    for canon in vocab:
        phrase = canon.replace("-", " ")
        if canon != phrase:
            pat = r"(?<![a-z0-9])(?:" + re.escape(canon) + r"|" + re.escape(phrase) + r")(?![a-z0-9])"
        else:
            pat = r"(?<![a-z0-9])" + re.escape(canon) + r"(?![a-z0-9])"
        enPatterns[canon] = re.compile(pat)

    for docIdx, (text, lang) in enumerate(zip(rawTexts, languages)):
        langLow = str(lang).strip().lower()
        if langLow.startswith("zh") or langLow == "chinese":
            if hasJieba:
                for token in jieba.lcut(text):
                    canon = aliasToCanonical.get(token.strip())
                    if canon in termToCol:
                        dtm[docIdx, termToCol[canon]] += 1
            else:
                remaining = text
                for alias in zhAliasesSorted:
                    count = remaining.count(alias)
                    if count > 0:
                        dtm[docIdx, termToCol[aliasToCanonical[alias]]] += count
                        remaining = remaining.replace(alias, " ")
        else:
            textLow = text.lower()
            for canon, pat in enPatterns.items():
                count = len(pat.findall(textLow))
                if count > 0:
                    dtm[docIdx, termToCol[canon]] += count

    docFreqs = (dtm > 0).sum(axis=0)
    maxDocFreq = int(np.floor(maxDocFreqRatio * len(rawTexts)))
    keepMask = (docFreqs >= minDocFreq) & (docFreqs <= maxDocFreq)
    keptVocab = [term for term, keep in zip(vocab, keepMask) if keep]
    return dtm[:, keepMask], keptVocab


def buildDomainLexicons(glossaryDf: pd.DataFrame) -> Dict[str, Set[str]]:
    """Build domain-term lookup sets from bilingual-domain-glossary.csv."""
    lexicons: Dict[str, Set[str]] = {}
    for domain, group in glossaryDf.groupby("DomainLexicon"):
        lexicons[str(domain)] = set(group["TermEN"].astype(str).str.strip())
    return lexicons


def verifyInputIntegrity(
    dtmDf: pd.DataFrame,
    dtdDf: pd.DataFrame,
    twDf: pd.DataFrame,
    glossaryDf: pd.DataFrame,
) -> List[str]:
    """Check cross-file structural, vocabulary, and probability consistency."""
    vocab = list(dtmDf.columns[4:])
    topicCols = [f"Topic{k}" for k in range(10)]

    if list(dtmDf["DocID"]) != list(dtdDf["DocID"]):
        raise ValueError("DocID ordering mismatch between DTM and document-topic table.")
    if list(glossaryDf["TermEN"]) != vocab:
        raise ValueError("Vocabulary mismatch between DTM and bilingual glossary.")
    if not set(twDf["TermEN"]).issubset(set(vocab)):
        raise ValueError("One or more top-10 topic words are absent from DTM vocabulary.")

    rowSums = dtdDf[topicCols].sum(axis=1).values
    if not np.allclose(rowSums, 1.0, atol=1e-5):
        raise ValueError("Document topic probabilities must sum to 1.0.")

    thetaECheck = dtdDf[["Topic1", "Topic4"]].sum(axis=1).values
    thetaUCheck = dtdDf[["Topic0", "Topic5", "Topic9"]].sum(axis=1).values
    if not np.allclose(thetaECheck, dtdDf["ThetaE"].values, atol=1e-4):
        raise ValueError("ThetaE does not match Topic1 + Topic4.")
    if not np.allclose(thetaUCheck, dtdDf["ThetaU"].values, atol=1e-4):
        raise ValueError("ThetaU does not match Topic0 + Topic5 + Topic9.")

    dtmTotals = dtmDf[vocab].sum(axis=0).values
    if not np.array_equal(dtmTotals, glossaryDf["CorpusTotalCount"].values):
        raise ValueError("CorpusTotalCount in glossary does not match DTM column totals.")

    return vocab


def fitLdaModel(
    dtm: np.ndarray,
    vocab: Sequence[str],
    numTopics: int,
    cfg: LdaConfig,
    backend: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, str, Optional[float]]:
    """
    Fit Variational Bayes LDA on the document-term matrix using gensim (if
    selected and installed) or scikit-learn.

    Returns (docTopics, topicWordMatrix, backendUsed, gensimCvOrNone).
    """
    useGensim = False
    if backend in ("auto", "gensim"):
        try:
            from gensim.corpora import Dictionary  # type: ignore
            from gensim.models import CoherenceModel, LdaModel  # type: ignore
            useGensim = True
        except ImportError:
            if backend == "gensim":
                raise RuntimeError("gensim backend requested, but gensim is not installed.")
            useGensim = False

    if useGensim:
        from gensim.corpora import Dictionary  # type: ignore
        from gensim.models import CoherenceModel, LdaModel  # type: ignore

        id2word = Dictionary([list(vocab)])
        corpus = [
            [(id2word.token2id[vocab[colIdx]], int(cnt)) for colIdx, cnt in enumerate(row) if cnt > 0]
            for row in dtm
        ]
        model = LdaModel(
            corpus=corpus,
            id2word=id2word,
            num_topics=numTopics,
            alpha=50.0 / float(numTopics),
            eta=cfg.topicWordPrior,
            passes=200,
            gamma_threshold=0.001,
            random_state=cfg.randomSeed,
            minimum_probability=0.0,
        )
        docTopics = np.zeros((dtm.shape[0], numTopics), dtype=np.float64)
        for docIdx, bow in enumerate(corpus):
            for topicId, prob in model.get_document_topics(bow, minimum_probability=0.0):
                docTopics[docIdx, topicId] = prob

        rawTopics = model.get_topics()
        colOrder = [id2word.token2id[term] for term in vocab]
        topicWord = rawTopics[:, colOrder]

        docTokenLists = [
            [vocab[colIdx] for colIdx, cnt in enumerate(row) if cnt > 0]
            for row in dtm
        ]
        cvModel = CoherenceModel(
            model=model,
            texts=docTokenLists,
            dictionary=id2word,
            coherence="c_v",
        )
        cvScore = float(cvModel.get_coherence())
        return docTopics, topicWord, "gensim", cvScore

    lda = LatentDirichletAllocation(
        n_components=numTopics,
        doc_topic_prior=cfg.docTopicPrior,
        topic_word_prior=cfg.topicWordPrior,
        max_iter=cfg.maxIter,
        learning_method="batch",
        random_state=cfg.randomSeed,
    )
    docTopics = lda.fit_transform(dtm)
    topicWord = lda.components_ / lda.components_.sum(axis=1, keepdims=True)
    return docTopics, topicWord, "sklearn", None


def computeCoherenceScores(
    dtm: np.ndarray,
    topicWordMatrix: np.ndarray,
    activeTopicIds: Optional[Sequence[int]] = None,
    topN: int = 10,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """Compute mean UMass and NPMI topic coherence from DTM co-occurrence counts."""
    nDocs = float(dtm.shape[0])
    binaryDtm = (dtm > 0).astype(np.float64)
    docFreq = binaryDtm.sum(axis=0)
    coDocFreq = binaryDtm.T @ binaryDtm

    topicIndices = (
        list(activeTopicIds)
        if activeTopicIds is not None and len(activeTopicIds) > 0
        else list(range(topicWordMatrix.shape[0]))
    )

    umassScores: List[float] = []
    npmiScores: List[float] = []

    for topicId in topicIndices:
        topIdx = np.argsort(topicWordMatrix[topicId])[::-1][:topN]
        pairUmass: List[float] = []
        pairNpmi: List[float] = []
        for m in range(1, len(topIdx)):
            wm = topIdx[m]
            for l in range(m):
                wl = topIdx[l]
                dl = max(docFreq[wl], 1.0)
                dm = max(docFreq[wm], 1.0)
                dml = coDocFreq[wm, wl]

                pairUmass.append(float(np.log((dml + 1.0) / dl)))

                pml = (dml + eps) / nDocs
                pm = dm / nDocs
                pl = dl / nDocs
                pmi = np.log(pml / (pm * pl))
                npmi = pmi / (-np.log(pml))
                pairNpmi.append(float(npmi))

        umassScores.append(float(np.mean(pairUmass)))
        npmiScores.append(float(np.mean(pairNpmi)))

    return float(np.mean(umassScores)), float(np.mean(npmiScores))


def classifyTopicsByLexicon(
    docTopics: np.ndarray,
    topicWordMatrix: np.ndarray,
    vocab: Sequence[str],
    lexicons: Dict[str, Set[str]],
    topN: int = 10,
    minHits: int = 3,
    minActiveMass: float = 0.05,
) -> pd.DataFrame:
    """
    Classify fitted LDA topics into ZE, ZU, or Excluded based on top-N lexicon
    matches and active corpus topic mass.
    """
    energyLex = lexicons.get("Energy", set())
    uamLex = lexicons.get("UAM", set())
    ciiLex = lexicons.get("CII-Cyber", set())
    topicMass = docTopics.sum(axis=0)

    records: List[Dict[str, object]] = []
    for topicId in range(topicWordMatrix.shape[0]):
        probs = topicWordMatrix[topicId] / topicWordMatrix[topicId].sum()
        topIdx = np.argsort(probs)[::-1][:topN]
        topTerms = [vocab[j] for j in topIdx]
        topProbs = [float(probs[j]) for j in topIdx]

        energyHits = sum(1 for t in topTerms if t in energyLex)
        uamHits = sum(1 for t in topTerms if t in uamLex)
        ciiHits = sum(1 for t in topTerms if t in ciiLex)
        massVal = float(topicMass[topicId])

        if massVal < minActiveMass:
            domainSet = "Excluded"
        elif energyHits >= minHits and uamHits < minHits:
            domainSet = "ZE"
        elif uamHits >= minHits and energyHits < minHits:
            domainSet = "ZU"
        else:
            domainSet = "Excluded"

        records.append(
            {
                "FittedTopicID": topicId,
                "DomainSet": domainSet,
                "CorpusTopicMass": round(massVal, 4),
                "EnergyTop10Hits": energyHits,
                "UAMTop10Hits": uamHits,
                "CIITop10Hits": ciiHits,
                "Top1Term": topTerms[0],
                "Top1Prob": round(topProbs[0], 4),
                "Top5Terms": "; ".join(topTerms[:5]),
            }
        )
    return pd.DataFrame(records)


def evaluateDualThresholds(
    docIds: Sequence[str],
    thetaE: np.ndarray,
    thetaU: np.ndarray,
    thetaGrid: Sequence[float],
) -> pd.DataFrame:
    """Evaluate integrated-zone occupancy (ThetaE > theta and ThetaU > theta)."""
    rows: List[Dict[str, object]] = []
    for theta in thetaGrid:
        bothMask = (thetaE > theta) & (thetaU > theta)
        energyOnly = (thetaE > theta) & (thetaU <= theta)
        uamOnly = (thetaU > theta) & (thetaE <= theta)
        ciiOther = (thetaE <= theta) & (thetaU <= theta)
        matchedIds = ";".join([doc for doc, flag in zip(docIds, bothMask) if flag])

        rows.append(
            {
                "ThresholdTheta": round(float(theta), 2),
                "TotalDocuments": len(docIds),
                "EnergyOnlyCount": int(energyOnly.sum()),
                "UAMOnlyCount": int(uamOnly.sum()),
                "CIIOrOtherCount": int(ciiOther.sum()),
                "IntegratedZoneCount": int(bothMask.sum()),
                "IntegratedZoneShare": round(float(bothMask.mean()), 4),
                "IntegratedDocIDs": matchedIds if matchedIds else "-",
            }
        )
    return pd.DataFrame(rows)


def runBorderlineSensitivity(dtdDf: pd.DataFrame, cfg: LdaConfig) -> pd.DataFrame:
    """
    Reproduce Supplementary Table S11 and Note S3 sensitivity checks by
    reassigning borderline Topics 2, 7, and 8 into ZE, ZU, or both.
    """
    topicCols = [f"Topic{k}" for k in range(10)]
    mat = dtdDf[topicCols].values
    isUam = (dtdDf["PolicyFamily"] == "CN_UAM").values
    isEnergy = (dtdDf["PolicyFamily"] == "CN_Energy").values

    scenarios = [
        ("Baseline (ZE={1,4}; ZU={0,5,9})", [1, 4], [0, 5, 9]),
        ("Reassign Topic 2 (Urban mobility) -> ZE", [1, 2, 4], [0, 5, 9]),
        ("Reassign Topic 2 (Urban mobility) -> ZU", [1, 4], [0, 2, 5, 9]),
        ("Reassign Topic 7 (UAM infra weak) -> ZU", [1, 4], [0, 5, 7, 9]),
        ("Reassign Topic 8 (Interface weak) -> ZE", [1, 4, 8], [0, 5, 9]),
        ("Reassign Topic 8 (Interface weak) -> ZU", [1, 4], [0, 5, 8, 9]),
        ("Reassign all borderline {2,7,8} -> both ZE & ZU", [1, 2, 4, 7, 8], [0, 2, 5, 7, 8, 9]),
    ]

    rows: List[Dict[str, object]] = []
    for label, zeIds, zuIds in scenarios:
        tE = mat[:, zeIds].sum(axis=1)
        tU = mat[:, zuIds].sum(axis=1)
        row: Dict[str, object] = {
            "SensitivityScenario": label,
            "MaxThetaEInUAMDocs": round(float(tE[isUam].max()), 4),
            "MaxThetaUInEnergyDocs": round(float(tU[isEnergy].max()), 4),
        }
        for theta in cfg.thetaGrid:
            colTag = f"IntegratedAt{int(round(theta * 100)):02d}"
            row[colTag] = int(((tE > theta) & (tU > theta)).sum())
        rows.append(row)

    return pd.DataFrame(rows)


def runMajorityRuleSensitivity(
    docTopics: np.ndarray,
    topicWordMatrix: np.ndarray,
    vocab: Sequence[str],
    lexicons: Dict[str, Set[str]],
    cfg: LdaConfig,
) -> pd.DataFrame:
    """Test sensitivity of ZE/ZU polarization to lexicon-majority thresholds (2, 3, 4)."""
    rows: List[Dict[str, object]] = []
    for minHits in cfg.majorityRuleGrid:
        summaryDf = classifyTopicsByLexicon(
            docTopics,
            topicWordMatrix,
            vocab,
            lexicons,
            topN=cfg.topWords,
            minHits=minHits,
            minActiveMass=cfg.minActiveTopicMass,
        )
        zeIds = summaryDf.loc[summaryDf["DomainSet"] == "ZE", "FittedTopicID"].tolist()
        zuIds = summaryDf.loc[summaryDf["DomainSet"] == "ZU", "FittedTopicID"].tolist()
        tE = docTopics[:, zeIds].sum(axis=1) if zeIds else np.zeros(docTopics.shape[0])
        tU = docTopics[:, zuIds].sum(axis=1) if zuIds else np.zeros(docTopics.shape[0])
        rows.append(
            {
                "MinLexiconHits": minHits,
                "NumZETopics": len(zeIds),
                "NumZUTopics": len(zuIds),
                "NumExcludedTopics": topicWordMatrix.shape[0] - len(zeIds) - len(zuIds),
                "IntegratedAt10": int(((tE > 0.10) & (tU > 0.10)).sum()),
                "IntegratedAt30": int(((tE > 0.30) & (tU > 0.30)).sum()),
            }
        )
    return pd.DataFrame(rows)


def runTopicCountSweep(
    dtm: np.ndarray,
    vocab: Sequence[str],
    lexicons: Dict[str, Set[str]],
    cfg: LdaConfig,
    backend: str = "auto",
) -> pd.DataFrame:
    """Evaluate coherence and integrated-zone occupancy over K in {5, 8, 10, 12, 15, 20}."""
    rows: List[Dict[str, object]] = []
    for numTopics in cfg.kSweepGrid:
        docTopics, topicWord, usedBackend, cvScore = fitLdaModel(
            dtm, vocab, numTopics, cfg, backend=backend
        )
        summaryDf = classifyTopicsByLexicon(
            docTopics,
            topicWord,
            vocab,
            lexicons,
            topN=cfg.topWords,
            minHits=cfg.minLexiconHits,
            minActiveMass=cfg.minActiveTopicMass,
        )
        activeIds = summaryDf.loc[
            summaryDf["CorpusTopicMass"] >= cfg.minActiveTopicMass, "FittedTopicID"
        ].tolist()
        umass, npmi = computeCoherenceScores(
            dtm, topicWord, activeTopicIds=activeIds, topN=cfg.topWords
        )
        zeIds = summaryDf.loc[summaryDf["DomainSet"] == "ZE", "FittedTopicID"].tolist()
        zuIds = summaryDf.loc[summaryDf["DomainSet"] == "ZU", "FittedTopicID"].tolist()

        tE = docTopics[:, zeIds].sum(axis=1) if zeIds else np.zeros(dtm.shape[0])
        tU = docTopics[:, zuIds].sum(axis=1) if zuIds else np.zeros(dtm.shape[0])

        rows.append(
            {
                "TopicCountK": numTopics,
                "Backend": usedBackend,
                "ActiveTopics": len(activeIds),
                "NumZETopics": len(zeIds),
                "NumZUTopics": len(zuIds),
                "NumExcludedTopics": numTopics - len(zeIds) - len(zuIds),
                "MeanUMassCoherence": round(umass, 4),
                "MeanNPMICoherence": round(npmi, 4),
                "GensimCvCoherence": round(cvScore, 4) if cvScore is not None else -1.0,
                "IntegratedAt10": int(((tE > 0.10) & (tU > 0.10)).sum()),
                "IntegratedAt30": int(((tE > 0.30) & (tU > 0.30)).sum()),
                "SelectedModelFlag": int(numTopics == cfg.numTopics),
            }
        )
    return pd.DataFrame(rows)


def savePolarizationFigure(dtdDf: pd.DataFrame, outPath: Path) -> None:
    """Save a two-panel institutional polarization diagnostic figure (Fig. 5 style)."""
    import matplotlib.pyplot as plt

    familyColors = {
        "CN_Energy": "#C85A00",
        "CN_CII": "#7D3C98",
        "CN_UAM": "#0072B2",
        "International": "#009E73",
    }
    familyMarkers = {
        "CN_Energy": "o",
        "CN_CII": "s",
        "CN_UAM": "^",
        "International": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=180)

    # Panel A: (ThetaE, ThetaU) institutional phase plane
    ax = axes[0]
    ax.fill_between([0.30, 1.06], 0.30, 1.06, color="#FADBD8", alpha=0.45, zorder=1)
    ax.axvline(0.30, color="#922B21", ls="--", lw=1.1, zorder=2)
    ax.axhline(0.30, color="#922B21", ls="--", lw=1.1, zorder=2)
    ax.text(
        0.68,
        0.68,
        "Integrated governance zone\n($\Theta^E > 0.30 \wedge \Theta^U > 0.30$)\n0 / 15 documents",
        ha="center",
        va="center",
        fontsize=9,
        color="#7B241C",
        fontweight="bold",
    )

    offsets = {
        "DOC_01": (-0.015, 0.015), "DOC_02": (0.015, 0.015),
        "DOC_03": (-0.015, -0.015), "DOC_04": (0.015, -0.015),
        "DOC_05": (-0.015, 0.015), "DOC_06": (0.015, 0.015),
        "DOC_07": (-0.015, -0.015), "DOC_13": (0.015, -0.015),
        "DOC_08": (-0.018, 0.015), "DOC_09": (0.000, 0.015),
        "DOC_10": (0.018, 0.015), "DOC_11": (-0.015, -0.015),
        "DOC_14": (0.003, -0.015), "DOC_15": (0.020, -0.015),
        "DOC_12": (0.000, 0.000),
    }

    for fam, grp in dtdDf.groupby("PolicyFamily", sort=False):
        xs = [float(rec["ThetaE"]) + offsets.get(rec["DocID"], (0.0, 0.0))[0] for rowIdx, rec in grp.iterrows()]
        ys = [float(rec["ThetaU"]) + offsets.get(rec["DocID"], (0.0, 0.0))[1] for rowIdx, rec in grp.iterrows()]
        ax.scatter(
            xs,
            ys,
            s=72,
            color=familyColors.get(fam, "#333333"),
            marker=familyMarkers.get(fam, "o"),
            edgecolors="white",
            linewidths=0.8,
            label=fam,
            zorder=4,
        )

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, 1.06)
    ax.set_xlabel(r"Energy-domain topic intensity ($\Theta^E$)")
    ax.set_ylabel(r"UAM-domain topic intensity ($\Theta^U$)")
    ax.set_title("Institutional Polarization in Policy Space (N = 15)")
    ax.legend(
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        loc="center",
        bbox_to_anchor=(0.64, 0.16),
        ncol=2,
    )
    ax.grid(alpha=0.25)

    # Panel B: Policy-family mean domain shares
    ax2 = axes[1]
    famMeans = dtdDf.groupby("PolicyFamily", sort=False)[
        ["ThetaE", "ThetaU", "ThetaCIIOther"]
    ].mean()
    xPos = np.arange(len(famMeans))
    barW = 0.25
    ax2.bar(xPos - barW, famMeans["ThetaE"], width=barW, color="#C85A00", label=r"Energy ($\Theta^E$)")
    ax2.bar(xPos, famMeans["ThetaU"], width=barW, color="#0072B2", label=r"UAM ($\Theta^U$)")
    ax2.bar(xPos + barW, famMeans["ThetaCIIOther"], width=barW, color="#7D3C98", label="CII / Other")
    ax2.set_xticks(xPos)
    ax2.set_xticklabels(famMeans.index, fontsize=9)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Mean topic share")
    ax2.set_title("Domain Specialization by Policy Family")
    ax2.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(outPath, bbox_inches="tight")
    plt.close(fig)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run cross-sector policy LDA polarization and robustness diagnostics."
    )
    parser.add_argument(
        "--data-dir",
        dest="dataDir",
        type=Path,
        default=Path("."),
        help="Directory containing input CSV files (default: current directory).",
    )
    parser.add_argument(
        "--output-dir",
        dest="outputDir",
        type=Path,
        default=Path("."),
        help="Directory to write diagnostic CSV and figure outputs (default: current directory).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "gensim", "sklearn"),
        default="auto",
        help="LDA inference backend: auto (gensim if available, else sklearn), gensim, or sklearn.",
    )
    parser.add_argument(
        "--run-k-sweep",
        dest="runKSweep",
        action="store_true",
        help="Run multi-K coherence and polarization sweep over K in {5, 8, 10, 12, 15, 20}.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a two-panel institutional polarization PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parseArgs()
    args.outputDir.mkdir(parents=True, exist_ok=True)
    cfg = LdaConfig()

    dtmDf = pd.read_csv(args.dataDir / "document-term-matrix.csv")
    dtdDf = pd.read_csv(args.dataDir / "document-topic-distributions.csv")
    twDf = pd.read_csv(args.dataDir / "topic-word-distributions.csv")
    glossaryDf = pd.read_csv(args.dataDir / "bilingual-domain-glossary.csv")

    vocab = verifyInputIntegrity(dtmDf, dtdDf, twDf, glossaryDf)
    dtm = dtmDf[vocab].values
    docIds = dtmDf["DocID"].tolist()
    lexicons = buildDomainLexicons(glossaryDf)

    # Fit Variational Bayes LDA (K = 10) directly on the 15 x 140 DTM
    docTopics, topicWord, usedBackend, cvScore = fitLdaModel(
        dtm, vocab, cfg.numTopics, cfg, backend=args.backend
    )
    refitSummary = classifyTopicsByLexicon(
        docTopics,
        topicWord,
        vocab,
        lexicons,
        topN=cfg.topWords,
        minHits=cfg.minLexiconHits,
        minActiveMass=cfg.minActiveTopicMass,
    )
    activeIds = refitSummary.loc[
        refitSummary["CorpusTopicMass"] >= cfg.minActiveTopicMass, "FittedTopicID"
    ].tolist()
    umass, npmi = computeCoherenceScores(
        dtm, topicWord, activeTopicIds=activeIds, topN=cfg.topWords
    )

    zeFit = refitSummary.loc[refitSummary["DomainSet"] == "ZE", "FittedTopicID"].tolist()
    zuFit = refitSummary.loc[refitSummary["DomainSet"] == "ZU", "FittedTopicID"].tolist()
    fitThetaE = docTopics[:, zeFit].sum(axis=1) if zeFit else np.zeros(len(docIds))
    fitThetaU = docTopics[:, zuFit].sum(axis=1) if zuFit else np.zeros(len(docIds))

    # Dual-threshold diagnostics (Table 2 and Table S11)
    threshShipped = evaluateDualThresholds(
        docIds, dtdDf["ThetaE"].values, dtdDf["ThetaU"].values, cfg.thetaGrid
    )
    threshRefit = evaluateDualThresholds(docIds, fitThetaE, fitThetaU, cfg.thetaGrid)

    # Robustness diagnostics (Table S11 and Note S3)
    borderlineDf = runBorderlineSensitivity(dtdDf, cfg)
    majorityDf = runMajorityRuleSensitivity(docTopics, topicWord, vocab, lexicons, cfg)

    threshPath = args.outputDir / "lda-dual-threshold-diagnostics.csv"
    borderlinePath = args.outputDir / "lda-borderline-sensitivity.csv"
    majorityPath = args.outputDir / "lda-majority-rule-sensitivity.csv"
    refitPath = args.outputDir / "lda-refit-topic-summary.csv"

    threshShipped.to_csv(threshPath, index=False)
    borderlineDf.to_csv(borderlinePath, index=False)
    majorityDf.to_csv(majorityPath, index=False)
    refitSummary.to_csv(refitPath, index=False)

    scCols = [f"SC{j}Covered" for j in range(1, 6)]
    totalScHits = int(dtdDf[scCols].values.sum())
    shippedAt30 = int(
        threshShipped.loc[threshShipped["ThresholdTheta"] == 0.30, "IntegratedZoneCount"].iloc[0]
    )
    refitAt30 = int(
        threshRefit.loc[threshRefit["ThresholdTheta"] == 0.30, "IntegratedZoneCount"].iloc[0]
    )

    print(
        f"Policy LDA complete (backend={usedBackend}, N={len(docIds)}, V={len(vocab)}, K={cfg.numTopics})"
    )
    print(f"  Active topics recovered: {len(activeIds)} (ZE={len(zeFit)}, ZU={len(zuFit)})")
    if cvScore is not None:
        print(f"  Coherence: UMass={umass:.4f}, NPMI={npmi:.4f}, Cv={cvScore:.4f}")
    else:
        print(f"  Coherence: UMass={umass:.4f}, NPMI={npmi:.4f}")
    print(
        f"  Integrated-zone docs (theta=0.30): shipped={shippedAt30}/{len(docIds)}, "
        f"refitted={refitAt30}/{len(docIds)}"
    )
    print(f"  Safety-constraint statutory hits (SC1-SC5): {totalScHits}/{len(docIds) * 5}")
    print(f"  Saved: {threshPath}")
    print(f"  Saved: {borderlinePath}")
    print(f"  Saved: {majorityPath}")
    print(f"  Saved: {refitPath}")

    if args.runKSweep:
        kSweepDf = runTopicCountSweep(dtm, vocab, lexicons, cfg, backend=args.backend)
        kSweepPath = args.outputDir / "lda-k-selection-sweep.csv"
        kSweepDf.to_csv(kSweepPath, index=False)
        print(f"  Saved: {kSweepPath}")

    if args.plot:
        figPath = args.outputDir / "policy-polarization-diagnostics.png"
        savePolarizationFigure(dtdDf, figPath)
        print(f"  Saved: {figPath}")


if __name__ == "__main__":
    main()
