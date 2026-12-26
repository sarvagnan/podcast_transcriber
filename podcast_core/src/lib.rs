//! Single-source Rust core for Podcast Transcriber (`WASM` + native `cdylib`).
//!
//! All core modules (`ad_classifier`, `transcript`, `combine`, `chapters`, `ads`, `speakers`)
//! are compiled with `unsafe_code = "deny"`. `unsafe` is strictly confined to `mod ffi`.

pub mod ad_classifier;
pub mod ads;
pub mod chapters;
pub mod combine;
pub mod speakers;
pub mod transcript;

#[allow(unsafe_code)]
mod ffi {
    use std::slice;

    use serde::Serialize;
    use serde::de::DeserializeOwned;

    use crate::ad_classifier::{
        ClassifyRequest, MaskRequest, Weights, classify_ads, mask_dai_turns, weights_cache,
    };
    use crate::ads::{
        ExtractSponsorsRequest, ExtractSponsorsResponse, PublishedChapterAdsRequest,
        PublishedChapterAdsResponse, TagAdsRequest, ads_from_published_chapters,
        extract_show_notes_sponsors, published_chapter_ad_sponsor, tag_turns_and_chapters_with_ads,
    };
    use crate::chapters::{
        AdaptiveDpRequest, BuildBeatsRequest, BuildBeatsResponse, NotesChaptersRequest,
        NotesChaptersResponse, adaptive_dp_segment, build_beats, chapters_from_notes,
    };
    use crate::combine::{
        CombineRequest, StallsRequest, StallsResponse, ValidRecoveryRequest, ValidRecoveryResponse,
        combine_transcript, speaker_stalls, valid_recovery,
    };
    use crate::speakers::{
        ResolveSpeakerNameRequest, ResolveSpeakerNameResponse, ResolveSpeakersRequest,
        ResolveSpeakersResponse, SpeakerCandidatesRequest, SpeakerCandidatesResponse,
        SpeakerEvidenceRequest, SpeakerEvidenceResponse, UniqueFirstsRequest, UniqueFirstsResponse,
        resolve_speaker_name, resolve_speakers, speaker_candidates, speaker_evidence,
        unique_credited_firsts,
    };
    use crate::transcript::{
        RestoreTextRequest, RestoreTextResponse, WordsTextRequest, WordsTextResponse,
        restore_text_with_flag, words_text,
    };

    fn box_bytes_into_raw(bytes: Vec<u8>, out_len: *mut u32) -> *mut u8 {
        if bytes.is_empty() {
            if !out_len.is_null() {
                unsafe { *out_len = 0 };
            }
            return std::ptr::null_mut();
        }
        let Ok(len_u32) = u32::try_from(bytes.len()) else {
            if !out_len.is_null() {
                unsafe { *out_len = 0 };
            }
            return std::ptr::null_mut();
        };
        let boxed: Box<[u8]> = bytes.into_boxed_slice();
        let ptr = Box::into_raw(boxed) as *mut u8;
        if !out_len.is_null() {
            unsafe { *out_len = len_u32 };
        }
        ptr
    }

    unsafe fn dispatch_json<Req, Resp, F>(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
        f: F,
    ) -> *mut u8
    where
        Req: DeserializeOwned,
        Resp: Serialize,
        F: FnOnce(Req) -> Resp,
    {
        if req_ptr.is_null() || req_len == 0 {
            return std::ptr::null_mut();
        }
        let req_bytes = unsafe { slice::from_raw_parts(req_ptr, req_len) };
        let Ok(req) = serde_json::from_slice::<Req>(req_bytes) else {
            return std::ptr::null_mut();
        };
        let resp = f(req);
        match serde_json::to_vec(&resp) {
            Ok(bytes) => box_bytes_into_raw(bytes, out_len_ptr),
            Err(_) => std::ptr::null_mut(),
        }
    }

    unsafe fn dispatch_json_f32<Req, Resp, F>(
        req_ptr: *const u8,
        req_len: usize,
        arr_ptr: *const f32,
        arr_len: usize,
        out_len_ptr: *mut u32,
        f: F,
    ) -> *mut u8
    where
        Req: DeserializeOwned,
        Resp: Serialize,
        F: FnOnce(Req, &[f32]) -> Resp,
    {
        if req_ptr.is_null() || req_len == 0 {
            return std::ptr::null_mut();
        }
        let req_bytes = unsafe { slice::from_raw_parts(req_ptr, req_len) };
        let Ok(req) = serde_json::from_slice::<Req>(req_bytes) else {
            return std::ptr::null_mut();
        };
        let arr: &[f32] = if !arr_ptr.is_null() && arr_len > 0 {
            unsafe { slice::from_raw_parts(arr_ptr, arr_len) }
        } else {
            &[]
        };
        let resp = f(req, arr);
        match serde_json::to_vec(&resp) {
            Ok(bytes) => box_bytes_into_raw(bytes, out_len_ptr),
            Err(_) => std::ptr::null_mut(),
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn pc_alloc_u8(len: usize) -> *mut u8 {
        if len == 0 {
            return std::ptr::null_mut();
        }
        let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
        Box::into_raw(boxed) as *mut u8
    }

    /// Free a byte buffer allocated by `pc_alloc_u8` or returned by a `pc_*_json` function.
    ///
    /// # Safety
    /// `ptr` must be null or a live pointer returned by this library with the exact matching `len`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_dealloc_u8(ptr: *mut u8, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe {
                let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn pc_alloc_f32(len: usize) -> *mut f32 {
        if len == 0 {
            return std::ptr::null_mut();
        }
        let boxed: Box<[f32]> = vec![0.0f32; len].into_boxed_slice();
        Box::into_raw(boxed) as *mut f32
    }

    /// Free an `f32` buffer allocated by `pc_alloc_f32`.
    ///
    /// # Safety
    /// `ptr` must be null or a live pointer returned by `pc_alloc_f32` with the exact matching `len`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_dealloc_f32(ptr: *mut f32, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe {
                let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
            }
        }
    }

    /// Parse and cache multimodal ad classifier weights from UTF-8 JSON bytes.
    ///
    /// # Safety
    /// If `ptr` is non-null, it must be valid for reads of `len` bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_set_ad_weights_json(ptr: *const u8, len: usize) -> i32 {
        if ptr.is_null() || len == 0 {
            return -1;
        }
        let bytes = unsafe { slice::from_raw_parts(ptr, len) };
        match serde_json::from_slice::<Weights>(bytes) {
            Ok(w) => {
                if let Ok(mut guard) = weights_cache().lock() {
                    *guard = Some(w);
                    0
                } else {
                    -2
                }
            }
            Err(_) => -1,
        }
    }

    /// Run multimodal ad classification from JSON request metadata and raw `f32` embedding/PCM slices.
    ///
    /// # Safety
    /// Non-null input pointers must be valid and properly aligned for reads of their given lengths,
    /// and if `out_len_ptr` is non-null it must be valid and aligned for a `u32` write.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_classify_ads_json(
        req_ptr: *const u8,
        req_len: usize,
        emb_ptr: *const f32,
        emb_len: usize,
        pcm_ptr: *const f32,
        pcm_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        if req_ptr.is_null() || req_len == 0 {
            return std::ptr::null_mut();
        }
        let req_bytes = unsafe { slice::from_raw_parts(req_ptr, req_len) };
        let Ok(req) = serde_json::from_slice::<ClassifyRequest>(req_bytes) else {
            return std::ptr::null_mut();
        };
        let emb: &[f32] = if !emb_ptr.is_null() && emb_len > 0 {
            unsafe { slice::from_raw_parts(emb_ptr, emb_len) }
        } else {
            &[]
        };
        let pcm: &[f32] = if !pcm_ptr.is_null() && pcm_len > 0 {
            unsafe { slice::from_raw_parts(pcm_ptr, pcm_len) }
        } else {
            &[]
        };

        classify_json(&req, out_len_ptr, |w| classify_ads(&req, emb, pcm, w))
    }

    fn classify_json(
        req: &ClassifyRequest,
        out_len_ptr: *mut u32,
        classify: impl FnOnce(&Weights) -> crate::ad_classifier::ClassifyResponse,
    ) -> *mut u8 {
        let res = if let Some(ref w) = req.weights {
            classify(w)
        } else {
            let Ok(guard) = weights_cache().lock() else {
                return std::ptr::null_mut();
            };
            let Some(ref w) = *guard else {
                return std::ptr::null_mut();
            };
            classify(w)
        };

        match serde_json::to_vec(&res) {
            Ok(bytes) => box_bytes_into_raw(bytes, out_len_ptr),
            Err(_) => std::ptr::null_mut(),
        }
    }

    // Optional exports keep the original no-import module and raw PCM ABI
    // usable by older loaders. Each synchronous call owns one pass per instance.
    #[cfg(target_arch = "wasm32")]
    mod stream {
        use super::*;
        use crate::ad_classifier::{AcousticPass, WINDOW, classify_ads_with_features};
        use std::cell::RefCell;

        struct Stream {
            req: ClassifyRequest,
            pass: AcousticPass,
            scratch: Vec<f32>,
            window: [u32; 3],
            done: bool,
        }

        thread_local! {
            static STREAM: RefCell<Option<Stream>> = const { RefCell::new(None) };
        }

        /// # Safety
        /// The request must be readable for `len` bytes.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn pc_ad_stream_begin(
            ptr: *const u8,
            len: usize,
            pcm_len: usize,
        ) -> bool {
            if ptr.is_null() || len == 0 || STREAM.with_borrow(Option::is_some) {
                return false;
            }
            let bytes = unsafe { slice::from_raw_parts(ptr, len) };
            let Ok(req) = serde_json::from_slice(bytes) else {
                return false;
            };
            STREAM.set(Some(Stream {
                req,
                pass: AcousticPass::new(pcm_len),
                scratch: vec![0.0; WINDOW.min(pcm_len)],
                window: [0; 3],
                done: false,
            }));
            true
        }

        /// Consume the last window and return [sample offset, count, destination]
        /// until all beats are complete. The descriptor is borrowed until the next call.
        #[unsafe(no_mangle)]
        pub extern "C" fn pc_ad_stream_next() -> *const u32 {
            STREAM.with_borrow_mut(|slot| {
                let Some(s) = slot else {
                    return std::ptr::null();
                };
                let previous = &s.scratch[..s.window[1] as usize];
                let Some(range) = s.pass.advance(&s.req.beats, previous) else {
                    s.done = true;
                    return std::ptr::null();
                };
                s.window = [
                    range.start as u32,
                    range.len() as u32,
                    s.scratch.as_mut_ptr() as u32,
                ];
                s.window.as_ptr()
            })
        }

        /// # Safety
        /// Embeddings must be readable for `len` floats and `out_len` writable for one u32.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn pc_ad_stream_finish(
            ptr: *const f32,
            len: usize,
            out_len: *mut u32,
        ) -> *mut u8 {
            let Some(s) = STREAM.take() else {
                return std::ptr::null_mut();
            };
            if !s.done || ptr.is_null() || len == 0 {
                return std::ptr::null_mut();
            }
            drop(s.scratch);
            let emb = unsafe { slice::from_raw_parts(ptr, len) };
            classify_json(&s.req, out_len, |w| {
                classify_ads_with_features(&s.req, emb, w, || s.pass.normalized(&s.req.beats))
            })
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn pc_ad_stream_abort() {
            STREAM.set(None);
        }
    }

    /// Filter transcript turns overlapping predicted DAI blocks and majority-DAI promo voices.
    ///
    /// # Safety
    /// If `req_ptr` is non-null it must be valid for reads of `req_len` bytes, and if
    /// `out_len_ptr` is non-null it must be valid and aligned for a `u32` write.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_mask_dai_turns_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: MaskRequest| {
                mask_dai_turns(&r)
            })
        }
    }

    /// Join word tokens respecting `before` separators.
    ///
    /// # Safety
    /// Valid UTF-8 JSON buffer at `req_ptr`/`req_len` and optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_words_text_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: WordsTextRequest| {
                WordsTextResponse {
                    text: words_text(&r.words),
                }
            })
        }
    }

    /// Re-attach raw transcript punctuation and spacing onto timed word anchors.
    ///
    /// # Safety
    /// Valid UTF-8 JSON buffer at `req_ptr`/`req_len` and optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_restore_text_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: RestoreTextRequest| {
                let (words, changed) = restore_text_with_flag(&r.words, &r.text);
                RestoreTextResponse { words, changed }
            })
        }
    }

    /// Detect frozen speaker probability regions over transcribed words.
    ///
    /// # Safety
    /// Valid JSON request and `f32` speaker probability slice; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_speaker_stalls_json(
        req_ptr: *const u8,
        req_len: usize,
        probs_ptr: *const f32,
        probs_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json_f32(
                req_ptr,
                req_len,
                probs_ptr,
                probs_len,
                out_len_ptr,
                |r: StallsRequest, probs| StallsResponse {
                    regions: speaker_stalls(
                        &r.word_starts,
                        probs,
                        r.frames,
                        r.num_speakers,
                        r.frame_sec,
                        r.min_prob,
                    ),
                },
            )
        }
    }

    /// Validate recovered speaker probabilities against frozen regions.
    ///
    /// # Safety
    /// Valid JSON request and `f32` fresh probability slice; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_valid_recovery_json(
        req_ptr: *const u8,
        req_len: usize,
        probs_ptr: *const f32,
        probs_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json_f32(
                req_ptr,
                req_len,
                probs_ptr,
                probs_len,
                out_len_ptr,
                |r: ValidRecoveryRequest, probs| ValidRecoveryResponse {
                    valid: valid_recovery(&r, probs),
                },
            )
        }
    }

    /// Align timed words to diarizer frame probabilities and smooth short flickers.
    ///
    /// # Safety
    /// Valid JSON request and `f32` probability slice; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_combine_transcript_json(
        req_ptr: *const u8,
        req_len: usize,
        probs_ptr: *const f32,
        probs_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json_f32(
                req_ptr,
                req_len,
                probs_ptr,
                probs_len,
                out_len_ptr,
                |r: CombineRequest, probs| combine_transcript(&r, probs),
            )
        }
    }

    /// Parse published timestamped chapters from show notes.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_chapters_from_notes_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: NotesChaptersRequest| {
                NotesChaptersResponse {
                    chapters: chapters_from_notes(&r.notes, r.duration),
                }
            })
        }
    }

    /// Flatten turns into ~45-word / ~18s semantic chapter beats.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_build_beats_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: BuildBeatsRequest| {
                BuildBeatsResponse {
                    beats: build_beats(&r.turns, r.target_words),
                }
            })
        }
    }

    /// Run O(N^2) variance-prior penalized DP chapter segmentation over flat `f32` embeddings.
    ///
    /// # Safety
    /// Valid JSON request and `f32` flat embedding slice; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_adaptive_dp_segment_json(
        req_ptr: *const u8,
        req_len: usize,
        emb_ptr: *const f32,
        emb_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json_f32(
                req_ptr,
                req_len,
                emb_ptr,
                emb_len,
                out_len_ptr,
                |r: AdaptiveDpRequest, emb| adaptive_dp_segment(&r, emb),
            )
        }
    }

    /// Classify a published chapter title as an ad/sponsor chapter or editorial.
    ///
    /// # Safety
    /// Valid JSON `{"title": "..."}` buffer; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_published_chapter_ad_sponsor_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        #[derive(serde::Deserialize)]
        struct Req {
            #[serde(default)]
            title: String,
        }
        #[derive(serde::Serialize)]
        struct Resp {
            sponsor: Option<String>,
        }
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: Req| Resp {
                sponsor: published_chapter_ad_sponsor(&r.title),
            })
        }
    }

    /// Derive external ad spans deterministically from published chapter markers.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_ads_from_published_chapters_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(
                req_ptr,
                req_len,
                out_len_ptr,
                |r: PublishedChapterAdsRequest| PublishedChapterAdsResponse {
                    ads: ads_from_published_chapters(&r.chapters, r.duration),
                },
            )
        }
    }

    /// Extract external sponsors & domains from show notes.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_extract_sponsors_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(
                req_ptr,
                req_len,
                out_len_ptr,
                |r: ExtractSponsorsRequest| ExtractSponsorsResponse {
                    sponsors: extract_show_notes_sponsors(&r),
                },
            )
        }
    }

    /// Compute non-destructive ad overlap tags for turns and chapters.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_tag_ads_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: TagAdsRequest| {
                tag_turns_and_chapters_with_ads(&r)
            })
        }
    }

    /// Extract host and guest candidates from RSS show and episode metadata.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_speaker_candidates_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(
                req_ptr,
                req_len,
                out_len_ptr,
                |r: SpeakerCandidatesRequest| SpeakerCandidatesResponse {
                    candidates: speaker_candidates(&r.context),
                },
            )
        }
    }

    /// Extract uniquely credited first names for vocative matching and prompt building.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_unique_credited_firsts_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(req_ptr, req_len, out_len_ptr, |r: UniqueFirstsRequest| {
                UniqueFirstsResponse {
                    firsts: unique_credited_firsts(&r.candidates),
                }
            })
        }
    }

    /// Select key introduction, exchange, and vocative evidence turns for Speaker ID prompts.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_speaker_evidence_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(
                req_ptr,
                req_len,
                out_len_ptr,
                |r: SpeakerEvidenceRequest| SpeakerEvidenceResponse {
                    picks: speaker_evidence(&r.turns, &r.candidates),
                },
            )
        }
    }

    /// Reconcile a proposed speaker name against credited RSS spellings.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_resolve_speaker_name_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(
                req_ptr,
                req_len,
                out_len_ptr,
                |r: ResolveSpeakerNameRequest| ResolveSpeakerNameResponse {
                    name: resolve_speaker_name(
                        &r.entry.name,
                        &r.entry.role,
                        r.entry.rss_name.as_deref(),
                        r.id,
                        &r.candidates,
                        r.match_role,
                    ),
                },
            )
        }
    }

    /// Rank transcript and feed evidence across all voices to resolve final speaker labels.
    ///
    /// # Safety
    /// Valid JSON request; optional aligned `out_len_ptr`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn pc_resolve_speakers_json(
        req_ptr: *const u8,
        req_len: usize,
        out_len_ptr: *mut u32,
    ) -> *mut u8 {
        unsafe {
            dispatch_json(
                req_ptr,
                req_len,
                out_len_ptr,
                |r: ResolveSpeakersRequest| ResolveSpeakersResponse {
                    speakers: resolve_speakers(&r.rows, &r.people, &r.turns, &r.context),
                },
            )
        }
    }
}

pub use ffi::{
    pc_adaptive_dp_segment_json, pc_ads_from_published_chapters_json, pc_alloc_f32, pc_alloc_u8,
    pc_build_beats_json, pc_chapters_from_notes_json, pc_classify_ads_json,
    pc_combine_transcript_json, pc_dealloc_f32, pc_dealloc_u8, pc_extract_sponsors_json,
    pc_mask_dai_turns_json, pc_published_chapter_ad_sponsor_json, pc_resolve_speaker_name_json,
    pc_resolve_speakers_json, pc_restore_text_json, pc_set_ad_weights_json,
    pc_speaker_candidates_json, pc_speaker_evidence_json, pc_speaker_stalls_json, pc_tag_ads_json,
    pc_unique_credited_firsts_json, pc_valid_recovery_json, pc_words_text_json,
};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::f64::consts::PI;

    use crate::ad_classifier::{
        BeatInput, ClassifyRequest, ClassifyResponse, FFT_N, Heads, MaskRequest, MaskResponse,
        MlpHead, SCALAR_DIM, SpanRange, Thresholds, TurnTiming, Weights, classify_ads,
        fft512_power, mask_dai_turns, smooth_and_extract_spans,
    };
    use crate::ads::{
        PublishedChapterInput, ads_from_published_chapters, published_chapter_ad_sponsor,
    };
    use crate::chapters::{
        AdaptiveDpRequest, DpBeatMeta, adaptive_dp_segment, chapters_from_notes,
    };
    use crate::combine::{CombineRequest, TimedWord, combine_transcript, speaker_stalls};
    use crate::transcript::{WordToken, restore_text, words_text};

    use super::*;

    fn tiny_weights(dim: usize) -> Weights {
        let f_dim = dim + SCALAR_DIM * 3;
        let head = MlpHead {
            w1: vec![vec![0.01, -0.02]; f_dim],
            b1: vec![0.1, -0.1],
            w2: vec![0.5, -0.5],
            b2: 0.0,
        };
        Weights {
            scaler_mean: vec![0.0; f_dim],
            scaler_scale: vec![1.0; f_dim],
            heads: Heads {
                dai: head.clone(),
                all: head,
            },
            thresholds: Thresholds {
                dai_mask: Some(0.5),
                dai_tag: Some(0.3),
                all_tag: Some(0.5),
            },
        }
    }

    #[test]
    fn fft_pure_tone_peaks_at_expected_bin() {
        let mut x = [0.0f64; FFT_N];
        let bin = 32usize;
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (2.0 * PI * (bin as f64) * (i as f64) / (FFT_N as f64)).sin();
        }
        let pow = fft512_power(&x);
        let peak_bin = pow
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(peak_bin, bin);
    }

    #[test]
    fn restore_text_preserves_cjk_and_punctuation() {
        let words = vec![
            WordToken {
                text: "Hello".into(),
                before: None,
                extra: Default::default(),
            },
            WordToken {
                text: "world".into(),
                before: None,
                extra: Default::default(),
            },
        ];
        let restored = restore_text(&words, "Hello, (world)!");
        assert_eq!(words_text(&restored), "Hello, (world)!");
        assert_eq!(restored[0].text, "Hello,");
        assert_eq!(restored[1].text, "(world)!");
    }

    #[test]
    fn combine_and_stalls_basic_behavior() {
        let frames = 1200usize;
        let probs = vec![0.1f32; frames * 8];
        let starts = vec![1.0, 2.0, 3.0];
        let regions = speaker_stalls(&starts, &probs, frames, 8, 0.01, 0.3);
        assert_eq!(regions.len(), 1);

        let mut ok_probs = vec![0.0f32; 200 * 8];
        for f in 0..200 {
            ok_probs[f * 8] = 0.9;
        }
        let res = combine_transcript(
            &CombineRequest {
                words: vec![
                    TimedWord {
                        text: "Hello".into(),
                        start: 0.1,
                        end: 0.4,
                        before: None,
                        extra: Default::default(),
                    },
                    TimedWord {
                        text: "there.".into(),
                        start: 0.5,
                        end: 0.9,
                        before: None,
                        extra: Default::default(),
                    },
                ],
                frames: 200,
                num_speakers: 8,
                frame_sec: 0.01,
                min_prob: 0.3,
                max_flip_run: 2,
                smoothing: "confidence".into(),
                min_majority: 0.65,
                max_turn_gap: Some(2.5),
                strip_closing_quotes: true,
                legacy: false,
                measure_leads: None,
                unresolved: None,
            },
            &ok_probs,
        );
        assert_eq!(res.turns.len(), 1);
        assert_eq!(res.turns[0].text, "Hello there.");
    }

    #[test]
    fn chapters_and_published_ads_work() {
        let chs = chapters_from_notes(
            "00:00 Intro\n05:00 Sponsor: Acme\n10:00 Main Topic",
            Some(900.0),
        );
        assert_eq!(chs.len(), 3);
        assert_eq!(
            published_chapter_ad_sponsor("Sponsor: Acme").as_deref(),
            Some("Acme")
        );
        assert_eq!(published_chapter_ad_sponsor("Advertising on the web"), None);
        let pub_in: Vec<PublishedChapterInput> = chs
            .iter()
            .map(|c| PublishedChapterInput {
                title: c.title.clone(),
                start_time: c.start_time,
                end_time: c.end_time,
            })
            .collect();
        let ads = ads_from_published_chapters(&pub_in, 900.0);
        assert_eq!(ads.len(), 1);
        assert_eq!(ads[0].sponsor, "Acme");
    }

    #[test]
    fn adaptive_dp_splits_two_distinct_topics() {
        let beats: Vec<DpBeatMeta> = (0..12)
            .map(|i| DpBeatMeta {
                start: (i as f64) * 20.0,
                end: ((i + 1) as f64) * 20.0,
                speaker: "Speaker 0".into(),
            })
            .collect();
        let mut embs = vec![0.0f32; 12 * 4];
        for i in 0..6 {
            embs[i * 4] = 1.0;
        }
        for i in 6..12 {
            embs[i * 4 + 1] = 1.0;
        }
        let res = adaptive_dp_segment(
            &AdaptiveDpRequest {
                beats,
                dim: 4,
                total_duration: 240.0,
                lam_scale: 2.0,
                min_len: 3,
                min_per_chapter_min: 10.0,
                max_per_chapter_min: 3.0,
            },
            &embs,
        );
        assert_eq!(res.cuts, vec![6]);
    }

    #[test]
    #[allow(unsafe_code)]
    fn ffi_alloc_dealloc_and_roundtrips() {
        assert!(pc_alloc_u8(0).is_null());
        assert!(pc_alloc_f32(0).is_null());
        unsafe {
            pc_dealloc_u8(std::ptr::null_mut(), 0);
            pc_dealloc_f32(std::ptr::null_mut(), 0);
        }

        let w = tiny_weights(4);
        let w_json = serde_json::json!({
            "scaler_mean": w.scaler_mean,
            "scaler_scale": w.scaler_scale,
            "heads": {
                "dai": { "w1": w.heads.dai.w1, "b1": w.heads.dai.b1, "w2": w.heads.dai.w2, "b2": w.heads.dai.b2 },
                "all": { "w1": w.heads.all.w1, "b1": w.heads.all.b1, "w2": w.heads.all.w2, "b2": w.heads.all.b2 }
            },
            "thresholds": { "dai_mask": 0.5, "all_tag": 0.5 }
        })
        .to_string();
        let w_buf = pc_alloc_u8(w_json.len());
        unsafe {
            std::ptr::copy_nonoverlapping(w_json.as_ptr(), w_buf, w_json.len());
            assert_eq!(pc_set_ad_weights_json(w_buf, w_json.len()), 0);
            pc_dealloc_u8(w_buf, w_json.len());
        }

        let req_json = serde_json::json!({
            "beats": [
                { "start": 0.0, "end": 18.0, "text": "Brought to you by Acme Corp.", "speaker_id": 2 },
                { "start": 20.0, "end": 40.0, "text": "Welcome back.", "speaker_id": 0 }
            ],
            "dim": 4,
            "duration": 600.0,
            "show_title": "Test Show",
            "sponsors": [{ "name": "Acme Corp" }]
        })
        .to_string();
        let req_buf = pc_alloc_u8(req_json.len());
        let emb_buf = pc_alloc_f32(8);
        let pcm_buf = pc_alloc_f32(1600);
        let mut out_len = 0u32;
        let parsed: ClassifyResponse = unsafe {
            std::ptr::copy_nonoverlapping(req_json.as_ptr(), req_buf, req_json.len());
            std::slice::from_raw_parts_mut(emb_buf, 8)
                .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            std::slice::from_raw_parts_mut(pcm_buf, 1600).fill(0.05);
            let out_ptr = pc_classify_ads_json(
                req_buf,
                req_json.len(),
                emb_buf,
                8,
                pcm_buf,
                1600,
                &mut out_len,
            );
            assert!(!out_ptr.is_null());
            let p = serde_json::from_slice(std::slice::from_raw_parts(out_ptr, out_len as usize))
                .unwrap();
            pc_dealloc_u8(out_ptr, out_len as usize);
            pc_dealloc_u8(req_buf, req_json.len());
            pc_dealloc_f32(emb_buf, 8);
            pc_dealloc_f32(pcm_buf, 1600);
            p
        };
        assert_eq!(parsed.dai_probs.len(), 2);

        let mask_json = serde_json::json!({
            "turns": [
                { "speaker": 3, "start": 0.0, "end": 25.0 },
                { "speaker": 0, "start": 30.0, "end": 500.0 }
            ],
            "dai_spans": [{ "start": 0.0, "end": 25.0 }],
            "duration": 500.0
        })
        .to_string();
        let m_buf = pc_alloc_u8(mask_json.len());
        let mut m_out_len = 0u32;
        let m_parsed: MaskResponse = unsafe {
            std::ptr::copy_nonoverlapping(mask_json.as_ptr(), m_buf, mask_json.len());
            let out_ptr = pc_mask_dai_turns_json(m_buf, mask_json.len(), &mut m_out_len);
            assert!(!out_ptr.is_null());
            let p = serde_json::from_slice(std::slice::from_raw_parts(out_ptr, m_out_len as usize))
                .unwrap();
            pc_dealloc_u8(out_ptr, m_out_len as usize);
            pc_dealloc_u8(m_buf, mask_json.len());
            p
        };
        assert_eq!(m_parsed.kept_indices, vec![1]);
    }

    mod property_tests {
        use proptest::prelude::*;

        use super::*;

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(64))]

            #[test]
            #[cfg_attr(miri, ignore)]
            fn fft_power_always_finite_and_positive(
                samples in prop::collection::vec(-1e4f64..1e4f64, FFT_N)
            ) {
                let mut arr = [0.0f64; FFT_N];
                arr.copy_from_slice(&samples);
                let pow = fft512_power(&arr);
                for &p in &pow {
                    prop_assert!(p.is_finite() && p > 0.0);
                }
            }

            #[test]
            #[cfg_attr(miri, ignore)]
            fn mask_dai_turns_preserves_safety_invariants(
                turn_specs in prop::collection::vec((-1i32..8, 0.0f64..1000.0, 0.1f64..120.0), 0..20),
                span_specs in prop::collection::vec((0.0f64..1000.0, 1.0f64..150.0), 0..6),
                duration in 0.0f64..1500.0,
            ) {
                let turns: Vec<TurnTiming> = turn_specs
                    .into_iter()
                    .map(|(spk, st, dt)| TurnTiming { speaker: spk, start: st, end: st + dt })
                    .collect();
                let dai_spans: Vec<SpanRange> = span_specs
                    .into_iter()
                    .map(|(st, dt)| SpanRange { start: st, end: st + dt })
                    .collect();
                let n = turns.len();
                let tot_dur: f64 = turns.iter().map(|t| (t.end - t.start).max(1e-6)).sum();

                let res = mask_dai_turns(&MaskRequest { turns: turns.clone(), dai_spans, duration });
                prop_assert_eq!(res.kept_indices.len() + res.masked_turn_count, n);
                for w in res.kept_indices.windows(2) {
                    prop_assert!(w[0] < w[1]);
                }
                if res.masked_turn_count > 0 {
                    let kept_dur: f64 = res.kept_indices.iter().map(|&i| (turns[i].end - turns[i].start).max(1e-6)).sum();
                    prop_assert!(!res.kept_indices.is_empty());
                    prop_assert!(kept_dur / tot_dur >= 0.4 - 1e-9);
                }
            }

            #[test]
            #[cfg_attr(miri, ignore)]
            fn smooth_spans_always_ordered_and_bounded(
                probs in prop::collection::vec(0.0f32..=1.0f32, 0..25),
                thresh in 0.0f64..=1.0f64,
                min_dur in 0.0f64..30.0f64,
                merge_gap in 0.0f64..20.0f64,
                bridge_gap in 0.0f64..50.0f64,
            ) {
                let mut t = 0.0;
                let beats: Vec<BeatInput> = (0..probs.len())
                    .map(|i| {
                        let st = t;
                        t += 15.0;
                        BeatInput { start: st, end: t, text: format!("beat {i}"), speaker_id: (i % 3) as i32 }
                    })
                    .collect();
                let spans = smooth_and_extract_spans(&probs, &beats, thresh, min_dur, merge_gap, bridge_gap);
                for sp in &spans {
                    prop_assert!(sp.start <= sp.end);
                    prop_assert!(sp.end - sp.start >= min_dur - 1e-9);
                    prop_assert!(sp.score.is_finite() && (0.0..=1.0).contains(&sp.score));
                    prop_assert!(!sp.beat_ids.is_empty());
                }
            }

            #[test]
            #[cfg_attr(miri, ignore)]
            fn classify_ads_outputs_finite_unit_probs(
                n_beats in 1usize..10,
                pcm_vals in prop::collection::vec(-1.0f32..=1.0f32, 0..2000),
            ) {
                let dim = 4usize;
                let beats: Vec<BeatInput> = (0..n_beats)
                    .map(|i| BeatInput {
                        start: (i as f64) * 10.0,
                        end: ((i + 1) as f64) * 10.0,
                        text: if i == 0 { "Sponsored by Example. Use promo code TEST.".into() } else { "Discussion.".into() },
                        speaker_id: (i % 2) as i32,
                    })
                    .collect();
                let emb = vec![0.5f32; n_beats * dim];
                let w = tiny_weights(dim);
                let req = ClassifyRequest {
                    beats,
                    dim,
                    duration: (n_beats as f64) * 10.0,
                    show_title: "Prop Show".into(),
                    sponsors: vec![crate::ad_classifier::SponsorInput { name: "Example".into() }],
                    weights: None,
                };
                let res = classify_ads(&req, &emb, &pcm_vals, &w);
                prop_assert_eq!(res.dai_probs.len(), n_beats);
                prop_assert_eq!(res.all_probs.len(), n_beats);
                for (&dp, &ap) in res.dai_probs.iter().zip(res.all_probs.iter()) {
                    prop_assert!(dp.is_finite() && (0.0..=1.0).contains(&dp));
                    prop_assert!(ap.is_finite() && (0.0..=1.0).contains(&ap));
                }
            }
        }
    }
}

#[cfg(kani)]
mod verification {
    use crate::ad_classifier::{finite_or, percentile_sorted, sample_index};

    #[kani::proof]
    fn verify_percentile_sorted_bounds() {
        let a: f64 = kani::any();
        let b: f64 = kani::any();
        let c: f64 = kani::any();
        let p: f64 = kani::any();
        kani::assume(a.is_finite() && b.is_finite() && c.is_finite());
        kani::assume(a >= -1e6 && c <= 1e6 && a <= b && b <= c);

        let arr = [a, b, c];
        let val = percentile_sorted(&arr, p);
        assert!(val.is_finite());
        assert!(val >= a && val <= c);
    }

    #[kani::proof]
    fn verify_sample_index_in_bounds() {
        let time_sec: f64 = kani::any();
        let sr: usize = kani::any();
        let max_len: usize = kani::any();
        kani::assume(sr <= 192_000);
        kani::assume(max_len <= 1_000_000_000);

        let idx = sample_index(time_sec, sr, max_len);
        assert!(idx <= max_len);
        if !time_sec.is_finite() || time_sec <= 0.0 {
            assert!(idx == 0);
        }
    }

    #[kani::proof]
    fn verify_finite_or_never_returns_non_finite() {
        let x: f64 = kani::any();
        let fb: f64 = kani::any();
        kani::assume(fb.is_finite());
        let out = finite_or(x, fb);
        assert!(out.is_finite());
    }
}
