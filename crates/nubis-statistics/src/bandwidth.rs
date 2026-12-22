use serde::{Deserialize, Serialize};

use crate::error::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BandwidthKind {
    Adaptive,
    Fixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BandwidthCriterion {
    Aicc,
    CrossValidation,
}

#[derive(Debug, Clone, Serialize)]
pub struct BandwidthSearch {
    pub criterion: BandwidthCriterion,
    pub candidate_count: usize,
    pub rejected_count: usize,
    pub is_near_upper_limit: bool,
}

pub struct BandwidthLimits {
    pub lower: f64,
    pub upper: f64,
}

struct Candidate {
    bandwidth: f64,
    score: Option<f64>,
}

struct CandidateScores<Score> {
    score: Score,
    scored: Vec<Candidate>,
}

impl<Score: Fn(f64) -> Option<f64>> CandidateScores<Score> {
    fn at(&mut self, bandwidth: f64) -> Option<f64> {
        if let Some(candidate) = self
            .scored
            .iter()
            .find(|candidate| candidate.bandwidth == bandwidth)
        {
            return candidate.score;
        }
        let score = (self.score)(bandwidth);
        self.scored.push(Candidate { bandwidth, score });
        score
    }
}

pub struct FoundBandwidth {
    pub bandwidth: f64,
    pub search: BandwidthSearch,
}

pub fn golden_section_search(
    limits: &BandwidthLimits,
    kind: BandwidthKind,
    criterion: BandwidthCriterion,
    score: impl Fn(f64) -> Option<f64>,
) -> Result<FoundBandwidth, Error> {
    // mgwr has this ratio and tolerance
    const SECTION: f64 = 0.38197;
    const SCORE_TOLERANCE: f64 = 1e-5;
    const NARROWEST_INTERVAL: f64 = 1e-4;
    let candidate_bandwidth = |bandwidth: f64| match kind {
        BandwidthKind::Adaptive => bandwidth.round_ties_even(),
        BandwidthKind::Fixed => bandwidth,
    };
    let mut scores = CandidateScores {
        score,
        scored: Vec::new(),
    };
    let BandwidthLimits {
        mut lower,
        mut upper,
    } = *limits;
    let mut left = lower + SECTION * (upper - lower);
    let mut right = upper - SECTION * (upper - lower);
    while upper - lower > NARROWEST_INTERVAL * upper {
        left = candidate_bandwidth(left);
        right = candidate_bandwidth(right);
        let is_left_better = match (scores.at(left), scores.at(right)) {
            (Some(left), Some(right)) if (left - right).abs() <= SCORE_TOLERANCE => break,
            (Some(left), Some(right)) => left < right,
            (Some(_), None) => true,
            // narrow bandwidths are the ones with too few features in reach
            (None, _) => false,
        };
        if is_left_better {
            upper = right;
            right = left;
            left = lower + SECTION * (upper - lower);
        } else {
            lower = left;
            left = right;
            right = upper - SECTION * (upper - lower);
        }
    }

    let (bandwidth, _) = scores
        .scored
        .iter()
        .filter_map(|candidate| Some((candidate.bandwidth, candidate.score?)))
        .min_by(|(_, one), (_, other)| one.total_cmp(other))
        .ok_or(Error::NoUsableBandwidth)?;
    Ok(FoundBandwidth {
        bandwidth,
        search: BandwidthSearch {
            criterion,
            candidate_count: scores.scored.len(),
            rejected_count: scores
                .scored
                .iter()
                .filter(|candidate| candidate.score.is_none())
                .count(),
            is_near_upper_limit: bandwidth >= 0.99 * limits.upper,
        },
    })
}
