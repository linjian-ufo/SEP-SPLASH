//! Budget in merged 32x32 tiles, not compressed bytes. One Qwen4 token
//! covers a 2x2 merge of 16x16 patches from two successive RGB frames.
use super::{Info, Options};
use anyhow::{Result, ensure};

pub const MAX_TOKENS: usize = 131_072;
pub const MAX_PAIRS: usize = 1024;
pub const STAMP_ALLOWANCE: usize = 16;

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub samples: usize,
    pub oversample: usize,
}

impl Plan {
    pub fn new(info: &Info, opts: &Options, budget: usize) -> Result<Self> {
        // Each group has its own timestamp and vision delimiters. Never consume
        // the reserved reply budget to meet an excessively high requested fps.
        let budget = budget.min(MAX_TOKENS);
        ensure!(
            budget >= 16 + STAMP_ALLOWANCE,
            "Insufficient context for video. Shorten the chat or reduce the output limit."
        );
        let fps = opts.fps.min(info.fps);
        let target = (info.seconds * fps).ceil().max(1.) as usize;
        let max_groups = (opts.max_frames / 2).min(MAX_PAIRS);
        let base_tiles =
            ((info.width * info.height / 1024).clamp(24, 80)).min(budget - STAMP_ALLOWANCE);
        let groups = target
            .div_ceil(2)
            .min(max_groups)
            .min(budget / (base_tiles + STAMP_ALLOWANCE))
            .max(1);
        let samples = target.min(groups * 2);
        let cap = (budget / groups - STAMP_ALLOWANCE).min(opts.max_tiles);
        let scale = (cap as f64 * 1024. / (info.width * info.height) as f64)
            .sqrt()
            .min(1.);
        let mut cols = (info.width as f64 * scale / 32.).round().clamp(1., 128.) as usize;
        let mut rows = (info.height as f64 * scale / 32.).round().clamp(1., 128.) as usize;
        // Reduce only the axis that best retains the original aspect ratio.
        while cols * rows > cap {
            if rows == 1 || (cols > 1 && cols * info.height > rows * info.width) {
                cols -= 1;
            } else {
                rows -= 1;
            }
        }
        let actual_fps = fps.min(samples as f64 / info.seconds);
        // Scan intermediate samples at a bounded rate for cuts. Only the best
        // candidate of each interval is retained. Long clips keep their entire
        // time range instead of truncating a prefix.
        let oversample = if opts.scene {
            let per_frame = cols * rows * 3072;
            let limit = (info.fps / actual_fps).floor() as usize;
            limit
                .min(4)
                .min(8192 / samples)
                .min((2usize << 30) / (per_frame * samples))
                .max(1)
        } else {
            1
        };
        Ok(Self {
            width: cols * 32,
            height: rows * 32,
            fps: actual_fps,
            samples,
            oversample,
        })
    }
    // Severe context pressure can put two members of one temporal patch
    // several seconds apart. In this case retain neighboring frames from a
    // single shot where possible. Keep the user's fixed-rate spacing when
    // scene detection is disabled or the requested fps fits.
    pub fn use_bursts(&self, opts: &Options) -> bool {
        opts.scene && self.oversample > 1 && self.fps < 1. && self.fps + 1e-6 < opts.fps
    }
    pub fn select(&self, opts: &Options, group: usize, scores: &[f64]) -> [Option<usize>; 2] {
        let n = scores.len();
        if n == 0 {
            return [None, None];
        }
        let k = self.oversample;
        if self.use_bursts(opts) && n > k {
            let mut start = 0;
            let mut peak = opts.threshold;
            if group > 0 {
                for i in 0..n - 1 {
                    if scores[i] > peak && scores[i + 1] <= opts.threshold {
                        start = i;
                        peak = scores[i];
                    }
                }
            }
            return [Some(start), Some(start + 1)];
        }
        let best = |offset: usize| {
            if offset >= n {
                return None;
            }
            let mut pick = offset;
            if group > 0 || offset > 0 {
                for i in offset + 1..(offset + k).min(n) {
                    if scores[i] > scores[pick].max(opts.threshold) {
                        pick = i
                    }
                }
            }
            Some(pick)
        };
        [best(0), best(k)]
    }
    pub fn frame_bytes(&self) -> usize {
        self.width * self.height * 3
    }
    pub fn groups(&self) -> usize {
        self.samples.div_ceil(2)
    }
    pub fn tokens(&self) -> usize {
        self.width * self.height / 1024 * self.groups()
    }
}

// A 40x24 color signature handles chromatic cuts with similar luma. Comparing
// adjacent sampled frames keeps this O(duration), with constant extra storage.
pub fn signature(frame: &[u8], width: usize, height: usize) -> [u8; 2880] {
    let mut small = [0u8; 2880];
    for y in 0..24 {
        let row = ((2 * y + 1) * height / 48) * width;
        for x in 0..40 {
            let i = 3 * (row + (2 * x + 1) * width / 80);
            let j = 3 * (y * 40 + x);
            small[j..j + 3].copy_from_slice(&frame[i..i + 3]);
        }
    }
    small
}
pub fn change(a: &[u8; 2880], b: &[u8; 2880]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y) as usize)
        .sum::<usize>() as f64
        / (2880. * 255.)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fits_and_covers_the_tail() {
        for (w, h) in [
            (16, 900),
            (1920, 1080),
            (1080, 1920),
            (7680, 4320),
            (256, 256),
            (4096, 64),
        ] {
            for seconds in [0.05, 1.5, 24.6, 500., 3600., 7200.] {
                for budget in [32, 87, 128, 4096, 32768, 65536, 131072] {
                    let info = Info {
                        width: w,
                        height: h,
                        seconds,
                        fps: 30.,
                        ..Default::default()
                    };
                    let p = Plan::new(&info, &Options::default(), budget).unwrap();
                    assert!(p.tokens() + p.groups() * STAMP_ALLOWANCE <= budget);
                    assert!(
                        p.width.is_multiple_of(32) && p.height.is_multiple_of(32) && p.samples > 0
                    );
                    assert!(p.samples as f64 / p.fps + 1e-6 >= seconds);
                    assert!(p.samples * p.oversample <= 8192);
                    assert!(p.samples <= MAX_PAIRS * 2);
                }
            }
        }
    }
    #[test]
    fn preserve_nearby_frames_on_sparse_cuts() {
        let mut opts = Options::default();
        let p = Plan {
            width: 64,
            height: 64,
            fps: 0.25,
            samples: 8,
            oversample: 4,
        };
        let scores = [0., 0., 0.4, 0.1, 0.7, 0.9, 0.03, 0.7];
        assert_eq!(p.select(&opts, 1, &scores), [Some(5), Some(6)]);
        assert_eq!(p.select(&opts, 0, &scores), [Some(0), Some(1)]);
        assert_eq!(p.select(&opts, 1, &scores[..4]), [Some(2), None]);
        opts.fps = 0.25;
        assert_eq!(p.select(&opts, 1, &scores), [Some(2), Some(5)]);
    }
    #[test]
    fn cuts_use_color() {
        let r = signature(&[255, 0, 0].repeat(1024), 32, 32);
        let b = signature(&[0, 0, 255].repeat(1024), 32, 32);
        assert_eq!(change(&r, &r), 0.);
        assert!(change(&r, &b) > 0.6);
    }
}
