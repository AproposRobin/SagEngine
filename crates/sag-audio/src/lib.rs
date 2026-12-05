//! `sag-audio` — `kira`-backed 3D Spatial Audio, Procedural Greybox Synth Fallbacks,
//! Amortized Raycast Occlusion LPF, Acoustic Informative-Volume Reverb, and
//! Focused-Window-Only Multi-PIE Audio Router (`TDD-001` & `TDD-007` §1, §2, §3, §7).

use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use glam::{Quat, Vec3};
use kira::effect::filter::{FilterBuilder, FilterHandle, FilterMode};
use kira::effect::reverb::{ReverbBuilder, ReverbHandle};
use kira::sound::static_sound::{StaticSoundData, StaticSoundHandle, StaticSoundSettings};
use kira::track::{MainTrackBuilder, SpatialTrackBuilder, SpatialTrackDistances, SpatialTrackHandle};
use kira::{AudioManager, AudioManagerSettings, Decibels, DefaultBackend, Frame, Tween, Value};
use parking_lot::Mutex;
use sag_assets::{AssetId, AudioFallbackSynth};
use sag_world::PhysicsWorld;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum amortized raycast listener-to-emitter occlusion checks executed per frame (`TDD-007` §2).
pub const MAX_OCCLUSION_RAYS_PER_FRAME: usize = 8;

/// Errors emitted by `sag-audio`.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("kira initialization error: {0}")]
    Init(String),

    #[error("audio playback error: {0}")]
    Playback(String),
}

/// Opaque handle to a playing 3D spatial or 2D UI voice.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct VoiceHandle(pub u64);

impl VoiceHandle {
    pub const INVALID: Self = Self(0);
}

/// Built-in procedural synthesizer presets so greybox scenes sound alive before custom `.wav`/`.ogg`
/// recordings exist (`TDD-007` §1, §3, §6).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum SynthPreset {
    #[default]
    StoneThud,
    LaserZap,
    Footstep,
    Explosion,
    PortalHum,
    DashWhoosh,
    MetalClang,
    AmbientWind,
}

impl From<AudioFallbackSynth> for SynthPreset {
    fn from(v: AudioFallbackSynth) -> Self {
        match v {
            AudioFallbackSynth::StoneThud => SynthPreset::StoneThud,
            AudioFallbackSynth::LaserZap => SynthPreset::LaserZap,
            AudioFallbackSynth::Footstep => SynthPreset::Footstep,
            AudioFallbackSynth::Explosion => SynthPreset::Explosion,
            AudioFallbackSynth::PortalHum => SynthPreset::PortalHum,
            AudioFallbackSynth::DashWhoosh => SynthPreset::DashWhoosh,
            AudioFallbackSynth::MetalClang => SynthPreset::MetalClang,
            AudioFallbackSynth::AmbientWind => SynthPreset::AmbientWind,
        }
    }
}

/// 3D pose & velocity for an audio listener (`PlayerController` camera).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioTransform {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
}

impl Default for AudioTransform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
        }
    }
}

/// Parameters controlling a spatial 3D voice emission.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialVoiceParams {
    pub position: Vec3,
    pub velocity: Vec3,
    pub gain_db: f32,
    pub pitch: f32,
    pub min_distance_m: f32,
    pub max_distance_m: f32,
    pub looping: bool,
}

impl Default for SpatialVoiceParams {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            gain_db: 0.0,
            pitch: 1.0,
            min_distance_m: 1.5,
            max_distance_m: 32.0,
            looping: false,
        }
    }
}

/// Acoustic reverb preset carried on `InformativeVolume`s (`TDD-007` §2).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReverbPreset {
    #[default]
    None,
    SmallRoom,
    Courtyard,
    Cavern,
    Cathedral,
    MetalCorridor,
}

/// Acoustic zone reverb parameters applied to spatial emitters (`TDD-007` §2, §3).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReverbSpec {
    pub preset: ReverbPreset,
    pub wet_mix: f32,
    pub wall_absorption: f32,
}

impl Default for ReverbSpec {
    fn default() -> Self {
        Self {
            preset: ReverbPreset::None,
            wet_mix: 0.0,
            wall_absorption: 0.35,
        }
    }
}

/// Platform-agnostic 3D spatial audio backend trait (`TDD-007` §3).
pub trait AudioBackend: Send + Sync {
    fn set_listener(&mut self, listener_pose: AudioTransform, master_gain: f32);
    fn play_spatial(
        &mut self,
        clip: Option<AssetId>,
        audio_bytes: Option<&[u8]>,
        synth_fallback: SynthPreset,
        params: SpatialVoiceParams,
    ) -> VoiceHandle;
    fn update_occlusion_and_zones(
        &mut self,
        ray_occlusions: &[(VoiceHandle, f32)],
        active_reverb: Option<ReverbSpec>,
    );
    fn stop_voice(&mut self, handle: VoiceHandle);
    fn step_virtual_clock(&mut self, dt_sec: f32);
    fn active_voice_count(&self) -> usize;
    fn master_gain(&self) -> f32;
    fn listener_pose(&self) -> AudioTransform;
    fn voice_position(&self, handle: VoiceHandle) -> Option<Vec3>;
}

/// Generates deterministic `libm`-backed stereo `kira::Frame` waveforms for greybox synth presets!
pub fn synthesize_preset_frames(preset: SynthPreset, sample_rate: u32) -> Arc<[Frame]> {
    let sr = sample_rate.max(8_000) as f32;
    let duration_sec = match preset {
        SynthPreset::StoneThud => 0.22,
        SynthPreset::LaserZap => 0.18,
        SynthPreset::Footstep => 0.11,
        SynthPreset::Explosion => 0.55,
        SynthPreset::PortalHum => 0.45,
        SynthPreset::DashWhoosh => 0.20,
        SynthPreset::MetalClang => 0.32,
        SynthPreset::AmbientWind => 0.60,
    };
    let num_frames = ((sr * duration_sec) as usize).max(64);
    let mut frames = Vec::with_capacity(num_frames);
    let mut lfsr: u32 = 0xACE1_u32 ^ (preset as u32).wrapping_mul(0x9E37_79B9);
    let tau = core::f32::consts::TAU;

    for i in 0..num_frames {
        let t = (i as f32) / sr;
        let norm_t = (i as f32) / (num_frames as f32);
        // Deterministic xorshift noise in [-1.0, 1.0]
        lfsr ^= lfsr << 13;
        lfsr ^= lfsr >> 17;
        lfsr ^= lfsr << 5;
        let noise = ((lfsr & 0xFFFF) as f32 / 32767.5) - 1.0;

        let sample = match preset {
            SynthPreset::StoneThud => {
                let env = sag_kernel::math::exp_f32(-t * 22.0);
                let freq = 95.0 - 50.0 * norm_t;
                (sag_kernel::math::sin_f32(tau * freq * t) * 0.75 + noise * 0.25) * env
            }
            SynthPreset::LaserZap => {
                let env = sag_kernel::math::exp_f32(-t * 14.0);
                let phase = tau * (880.0 * t - 1800.0 * t * t);
                sag_kernel::math::sin_f32(phase) * env * 0.65
            }
            SynthPreset::Footstep => {
                let env = sag_kernel::math::exp_f32(-t * 36.0);
                (noise * 0.6 + sag_kernel::math::sin_f32(tau * 120.0 * t) * 0.4) * env * 0.5
            }
            SynthPreset::Explosion => {
                let env = sag_kernel::math::exp_f32(-t * 5.5);
                let sub = sag_kernel::math::sin_f32(tau * 52.0 * t);
                (noise * 0.7 + sub * 0.5) * env * 0.8
            }
            SynthPreset::PortalHum => {
                let fade = (norm_t * 8.0).min(1.0) * ((1.0 - norm_t) * 8.0).min(1.0);
                let chord = sag_kernel::math::sin_f32(tau * 110.0 * t) * 0.45
                    + sag_kernel::math::sin_f32(tau * 165.0 * t) * 0.30;
                chord * fade * 0.45
            }
            SynthPreset::DashWhoosh => {
                let bell = sag_kernel::math::sin_f32(core::f32::consts::PI * norm_t);
                let sweep = sag_kernel::math::sin_f32(tau * (220.0 + 420.0 * norm_t) * t);
                (noise * 0.55 + sweep * 0.35) * bell * 0.65
            }
            SynthPreset::MetalClang => {
                let env = sag_kernel::math::exp_f32(-t * 11.0);
                let ring = sag_kernel::math::sin_f32(tau * 540.0 * t) * 0.45
                    + sag_kernel::math::sin_f32(tau * 1270.0 * t) * 0.35
                    + sag_kernel::math::sin_f32(tau * 2110.0 * t) * 0.20;
                ring * env * 0.6
            }
            SynthPreset::AmbientWind => {
                let swell = 0.5 + 0.5 * sag_kernel::math::sin_f32(tau * 1.5 * t);
                noise * swell * 0.20
            }
        };
        let clamped = sample.clamp(-0.98, 0.98);
        frames.push(Frame::new(clamped, clamped));
    }
    Arc::from(frames)
}

/// Maps normalized occlusion `[0.0 = clear .. 1.0 = solid wall]` to a smooth low-pass filter cutoff (`Hz`).
#[inline]
pub fn occlusion_to_cutoff_hz(occlusion_01: f32) -> f64 {
    let occ = occlusion_01.clamp(0.0, 1.0) as f64;
    // Exponential perceptual curve from 20,000 Hz (clear) down to 650 Hz (fully occluded).
    20_000.0 * (650.0_f64 / 20_000.0_f64).powf(occ)
}

/// Converts linear gain `[0.0 .. 2.0]` into `kira::Decibels`.
#[inline]
pub fn linear_gain_to_decibels(gain: f32) -> Decibels {
    if gain <= 1e-5 {
        Decibels::SILENCE
    } else {
        Decibels(20.0 * gain.log10())
    }
}

#[derive(Clone, Debug)]
struct VirtualVoiceState {
    params: SpatialVoiceParams,
    occlusion: f32,
    cutoff_hz: f64,
    remaining_sec: f32,
}

/// Zero-overhead headless / dedicated server / CI [`AudioBackend`] (`0 MB` OS audio footprint).
#[derive(Debug)]
pub struct NullAudioBackend {
    next_id: AtomicU64,
    listener: AudioTransform,
    master_gain: f32,
    active_reverb: Option<ReverbSpec>,
    voices: BTreeMap<VoiceHandle, VirtualVoiceState>,
}

impl Default for NullAudioBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl NullAudioBackend {
    pub fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            listener: AudioTransform::default(),
            master_gain: 1.0,
            active_reverb: None,
            voices: BTreeMap::new(),
        }
    }

    pub fn listener(&self) -> AudioTransform {
        self.listener
    }

    pub fn active_reverb(&self) -> Option<ReverbSpec> {
        self.active_reverb
    }

    pub fn voice_cutoff_hz(&self, handle: VoiceHandle) -> Option<f64> {
        self.voices.get(&handle).map(|v| v.cutoff_hz)
    }
}

impl AudioBackend for NullAudioBackend {
    fn set_listener(&mut self, listener_pose: AudioTransform, master_gain: f32) {
        self.listener = listener_pose;
        self.master_gain = master_gain.clamp(0.0, 2.0);
    }

    fn play_spatial(
        &mut self,
        _clip: Option<AssetId>,
        _audio_bytes: Option<&[u8]>,
        synth_fallback: SynthPreset,
        params: SpatialVoiceParams,
    ) -> VoiceHandle {
        let id = VoiceHandle(self.next_id.fetch_add(1, Ordering::Relaxed));
        let est_dur = if params.looping {
            f32::INFINITY
        } else {
            match synth_fallback {
                SynthPreset::Explosion | SynthPreset::AmbientWind => 0.60,
                _ => 0.25,
            }
        };
        self.voices.insert(
            id,
            VirtualVoiceState {
                params,
                occlusion: 0.0,
                cutoff_hz: 20_000.0,
                remaining_sec: est_dur,
            },
        );
        id
    }

    fn update_occlusion_and_zones(
        &mut self,
        ray_occlusions: &[(VoiceHandle, f32)],
        active_reverb: Option<ReverbSpec>,
    ) {
        self.active_reverb = active_reverb;
        for &(handle, occ) in ray_occlusions {
            if let Some(v) = self.voices.get_mut(&handle) {
                v.occlusion = occ.clamp(0.0, 1.0);
                v.cutoff_hz = occlusion_to_cutoff_hz(v.occlusion);
            }
        }
    }

    fn stop_voice(&mut self, handle: VoiceHandle) {
        self.voices.remove(&handle);
    }

    fn step_virtual_clock(&mut self, dt_sec: f32) {
        let dt = dt_sec.max(0.0);
        self.voices.retain(|_, v| {
            if v.remaining_sec.is_finite() {
                v.remaining_sec -= dt;
                v.remaining_sec > 0.0
            } else {
                true
            }
        });
    }

    fn active_voice_count(&self) -> usize {
        self.voices.len()
    }

    fn master_gain(&self) -> f32 {
        self.master_gain
    }

    fn listener_pose(&self) -> AudioTransform {
        self.listener
    }

    fn voice_position(&self, handle: VoiceHandle) -> Option<Vec3> {
        self.voices.get(&handle).map(|v| v.params.position)
    }
}

struct LiveKiraVoice {
    sound: StaticSoundHandle,
    _spatial_track: SpatialTrackHandle,
    filter: FilterHandle,
    params: SpatialVoiceParams,
    remaining_sec: f32,
}

struct KiraDriverState {
    manager: AudioManager<DefaultBackend>,
    listener: kira::listener::ListenerHandle,
    reverb_handle: ReverbHandle,
    preset_cache: BTreeMap<SynthPreset, StaticSoundData>,
    decoded_cache: BTreeMap<AssetId, StaticSoundData>,
    voices: BTreeMap<VoiceHandle, LiveKiraVoice>,
}

/// Real-time `kira` 3D spatial audio backend with automatic headless fallback (`TDD-007` §1, §2, §3).
pub struct KiraAudioBackend {
    next_id: AtomicU64,
    listener_pose: AudioTransform,
    master_gain: f32,
    active_reverb: Option<ReverbSpec>,
    live: Option<Mutex<KiraDriverState>>,
    fallback: NullAudioBackend,
}

// SAFETY: All `kira` handles (`AudioManager`, `ListenerHandle`, `SpatialTrackHandle`, `StaticSoundHandle`)
// are strictly guarded behind `parking_lot::Mutex` and never accessed concurrently without locking.
unsafe impl Send for KiraAudioBackend {}
unsafe impl Sync for KiraAudioBackend {}

impl KiraAudioBackend {
    /// Initializes a real-time `cpal` `kira::AudioManager`, falling back cleanly to virtual mixing
    /// if the host OS has no active audio output endpoint (e.g., headless CI servers).
    pub fn new_or_fallback() -> Self {
        let live = Self::try_init_kira().ok().map(Mutex::new);
        Self {
            next_id: AtomicU64::new(1),
            listener_pose: AudioTransform::default(),
            master_gain: 1.0,
            active_reverb: None,
            live,
            fallback: NullAudioBackend::new(),
        }
    }

    fn try_init_kira() -> Result<KiraDriverState, AudioError> {
        let mut main_track_builder = MainTrackBuilder::new();
        let reverb_handle =
            main_track_builder.add_effect(ReverbBuilder::new().mix(Value::Fixed(kira::Mix(0.0))));
        let settings = AudioManagerSettings {
            main_track_builder,
            ..AudioManagerSettings::default()
        };
        let mut manager = AudioManager::<DefaultBackend>::new(settings)
            .map_err(|e| AudioError::Init(e.to_string()))?;

        let listener = manager
            .add_listener([0.0f32, 0.0, 0.0], [0.0f32, 0.0, 0.0, 1.0])
            .map_err(|e| AudioError::Init(e.to_string()))?;

        let mut preset_cache = BTreeMap::new();
        for preset in [
            SynthPreset::StoneThud,
            SynthPreset::LaserZap,
            SynthPreset::Footstep,
            SynthPreset::Explosion,
            SynthPreset::PortalHum,
            SynthPreset::DashWhoosh,
            SynthPreset::MetalClang,
            SynthPreset::AmbientWind,
        ] {
            let frames = synthesize_preset_frames(preset, 44_100);
            preset_cache.insert(
                preset,
                StaticSoundData {
                    sample_rate: 44_100,
                    frames,
                    settings: StaticSoundSettings::new(),
                    slice: None,
                },
            );
        }

        Ok(KiraDriverState {
            manager,
            listener,
            reverb_handle,
            preset_cache,
            decoded_cache: BTreeMap::new(),
            voices: BTreeMap::new(),
        })
    }

    #[inline]
    pub fn is_hardware_active(&self) -> bool {
        self.live.is_some()
    }
}

impl AudioBackend for KiraAudioBackend {
    fn set_listener(&mut self, listener_pose: AudioTransform, master_gain: f32) {
        self.listener_pose = listener_pose;
        self.master_gain = master_gain.clamp(0.0, 2.0);
        self.fallback.set_listener(listener_pose, self.master_gain);

        if let Some(ref live_mtx) = self.live {
            let mut drv = live_mtx.lock();
            let tween = Tween {
                duration: Duration::from_millis(15),
                ..Default::default()
            };
            drv.listener
                .set_position(listener_pose.position.to_array(), tween);
            drv.listener
                .set_orientation(listener_pose.rotation.to_array(), tween);
            drv.manager
                .main_track()
                .set_volume(linear_gain_to_decibels(self.master_gain), tween);
        }
    }

    fn play_spatial(
        &mut self,
        clip: Option<AssetId>,
        audio_bytes: Option<&[u8]>,
        synth_fallback: SynthPreset,
        params: SpatialVoiceParams,
    ) -> VoiceHandle {
        let Some(ref live_mtx) = self.live else {
            return self
                .fallback
                .play_spatial(clip, audio_bytes, synth_fallback, params);
        };

        let mut drv = live_mtx.lock();
        // Enforce 64-voice spatial mixer cap (`TDD-007` §5).
        if drv.voices.len() >= 64 {
            if let Some(&oldest_id) = drv.voices.keys().next() {
                if let Some(mut old_v) = drv.voices.remove(&oldest_id) {
                    old_v.sound.stop(Tween::default());
                }
            }
        }

        let sound_data: StaticSoundData = if let (Some(cid), Some(bytes)) = (clip, audio_bytes) {
            if let Some(cached) = drv.decoded_cache.get(&cid) {
                cached.clone()
            } else if let Ok(parsed) = StaticSoundData::from_cursor(Cursor::new(bytes.to_vec())) {
                drv.decoded_cache.insert(cid, parsed.clone());
                parsed
            } else {
                drv.preset_cache[&synth_fallback].clone()
            }
        } else if let Some(cid) = clip.and_then(|c| drv.decoded_cache.get(&c).cloned()) {
            cid
        } else {
            drv.preset_cache[&synth_fallback].clone()
        };

        let mut spatial_builder = SpatialTrackBuilder::new()
            .distances(SpatialTrackDistances {
                min_distance: params.min_distance_m.max(0.1),
                max_distance: params.max_distance_m.max(params.min_distance_m + 0.5),
            })
            .volume(Decibels(params.gain_db));
        let filter = spatial_builder.add_effect(
            FilterBuilder::new()
                .mode(FilterMode::LowPass)
                .cutoff(Value::Fixed(20_000.0)),
        );

        let listener_id = drv.listener.id();
        let Ok(mut spatial_track) = drv.manager.add_spatial_sub_track(
            listener_id,
            params.position.to_array(),
            spatial_builder,
        ) else {
            drop(drv);
            return self
                .fallback
                .play_spatial(clip, audio_bytes, synth_fallback, params);
        };

        let mut configured = sound_data.playback_rate(params.pitch.clamp(0.25, 4.0) as f64);
        if params.looping {
            configured = configured.loop_region(..);
        }
        let dur_sec = if params.looping {
            f32::INFINITY
        } else {
            configured.duration().as_secs_f32().max(0.05)
        };

        let Ok(sound_handle) = spatial_track.play(configured) else {
            drop(drv);
            return self
                .fallback
                .play_spatial(clip, audio_bytes, synth_fallback, params);
        };

        let handle = VoiceHandle(self.next_id.fetch_add(1, Ordering::Relaxed));
        drv.voices.insert(
            handle,
            LiveKiraVoice {
                sound: sound_handle,
                _spatial_track: spatial_track,
                filter,
                params,
                remaining_sec: dur_sec,
            },
        );
        handle
    }

    fn update_occlusion_and_zones(
        &mut self,
        ray_occlusions: &[(VoiceHandle, f32)],
        active_reverb: Option<ReverbSpec>,
    ) {
        self.active_reverb = active_reverb;
        self.fallback
            .update_occlusion_and_zones(ray_occlusions, active_reverb);

        if let Some(ref live_mtx) = self.live {
            let mut drv = live_mtx.lock();
            let tween = Tween {
                duration: Duration::from_millis(35),
                ..Default::default()
            };
            let wet = active_reverb
                .filter(|r| r.preset != ReverbPreset::None)
                .map(|r| r.wet_mix.clamp(0.0, 1.0))
                .unwrap_or(0.0);
            drv.reverb_handle.set_mix(kira::Mix(wet), tween);

            for &(vh, occ) in ray_occlusions {
                if let Some(voice) = drv.voices.get_mut(&vh) {
                    voice.filter.set_cutoff(occlusion_to_cutoff_hz(occ), tween);
                }
            }
        }
    }

    fn stop_voice(&mut self, handle: VoiceHandle) {
        self.fallback.stop_voice(handle);
        if let Some(ref live_mtx) = self.live {
            if let Some(mut v) = live_mtx.lock().voices.remove(&handle) {
                v.sound.stop(Tween {
                    duration: Duration::from_millis(20),
                    ..Default::default()
                });
            }
        }
    }

    fn step_virtual_clock(&mut self, dt_sec: f32) {
        self.fallback.step_virtual_clock(dt_sec);
        if let Some(ref live_mtx) = self.live {
            let dt = dt_sec.max(0.0);
            live_mtx.lock().voices.retain(|_, v| {
                if v.remaining_sec.is_finite() {
                    v.remaining_sec -= dt;
                    v.remaining_sec > 0.0
                } else {
                    true
                }
            });
        }
    }

    fn active_voice_count(&self) -> usize {
        if let Some(ref live_mtx) = self.live {
            live_mtx.lock().voices.len()
        } else {
            self.fallback.active_voice_count()
        }
    }

    fn master_gain(&self) -> f32 {
        self.master_gain
    }

    fn listener_pose(&self) -> AudioTransform {
        self.listener_pose
    }

    fn voice_position(&self, handle: VoiceHandle) -> Option<Vec3> {
        if let Some(ref live_mtx) = self.live {
            live_mtx.lock().voices.get(&handle).map(|v| v.params.position)
        } else {
            self.fallback.voice_position(handle)
        }
    }
}

/// Focused-Window-Only Multi-Window PIE Audio Router (`TDD-007` §2 & §7 Risk #2).
///
/// Guarantees that in Multi-Window PIE (`1..4` client windows), **only the OS-focused window
/// outputs `1.0` master gain**, while unfocused PIE windows advance virtual voice timelines at
/// `0.0` gain so switching focus (`Alt+Tab` / click) never causes 4-listener echo or phase cancellation!
pub struct MultiPieAudioFocusRouter {
    focused_instance: String,
    user_master_volume: f32,
    backends: BTreeMap<String, Box<dyn AudioBackend>>,
    occlusion_cursor: usize,
}

impl Default for MultiPieAudioFocusRouter {
    fn default() -> Self {
        Self::new("editor")
    }
}

impl MultiPieAudioFocusRouter {
    pub fn new(initial_focused: impl Into<String>) -> Self {
        Self {
            focused_instance: initial_focused.into(),
            user_master_volume: 1.0,
            backends: BTreeMap::new(),
            occlusion_cursor: 0,
        }
    }

    pub fn register_instance(
        &mut self,
        instance_id: impl Into<String>,
        mut backend: Box<dyn AudioBackend>,
    ) {
        let id = instance_id.into();
        let gain = if id == self.focused_instance {
            self.user_master_volume
        } else {
            0.0
        };
        let existing_pose = backend.listener_pose();
        backend.set_listener(existing_pose, gain);
        self.backends.insert(id, backend);
    }

    pub fn remove_instance(&mut self, instance_id: &str) {
        self.backends.remove(instance_id);
    }

    /// Switches OS window focus: immediately unmutes `focused_id` (`1.0 * user_master_volume`)
    /// and mutes all sibling PIE instances (`0.0` gain) while preserving each instance's listener pose!
    pub fn set_focused_instance(&mut self, focused_id: impl Into<String>) {
        let target = focused_id.into();
        self.focused_instance = target.clone();
        for (id, backend) in &mut self.backends {
            let gain = if *id == target {
                self.user_master_volume
            } else {
                0.0
            };
            let pose = backend.listener_pose();
            backend.set_listener(pose, gain);
        }
    }

    pub fn focused_instance(&self) -> &str {
        &self.focused_instance
    }

    pub fn backend(&self, instance_id: &str) -> Option<&dyn AudioBackend> {
        self.backends.get(instance_id).map(|b| &**b)
    }

    pub fn backend_mut(&mut self, instance_id: &str) -> Option<&mut (dyn AudioBackend + '_)> {
        let b = self.backends.get_mut(instance_id)?;
        Some(&mut **b)
    }

    /// Updates listener pose for `instance_id` while enforcing the Multi-PIE focus mute invariant!
    pub fn update_instance_listener(&mut self, instance_id: &str, pose: AudioTransform) {
        let gain = if instance_id == self.focused_instance {
            self.user_master_volume
        } else {
            0.0
        };
        if let Some(b) = self.backends.get_mut(instance_id) {
            b.set_listener(pose, gain);
        }
    }

    /// Amortizes up to [`MAX_OCCLUSION_RAYS_PER_FRAME`] (`8`) physics raycasts between `listener_pos`
    /// and active spatial emitters (`TDD-007` §2).
    pub fn step_amortized_occlusion(
        &mut self,
        instance_id: &str,
        listener_pos: Vec3,
        voices: &[VoiceHandle],
        physics: &PhysicsWorld,
        active_reverb: Option<ReverbSpec>,
    ) {
        let Some(backend) = self.backends.get_mut(instance_id) else {
            return;
        };
        if voices.is_empty() {
            backend.update_occlusion_and_zones(&[], active_reverb);
            return;
        }
        let budget = voices.len().min(MAX_OCCLUSION_RAYS_PER_FRAME);
        let mut results = Vec::with_capacity(budget);
        for _ in 0..budget {
            let idx = self.occlusion_cursor % voices.len();
            self.occlusion_cursor = self.occlusion_cursor.wrapping_add(1);
            let vh = voices[idx];
            if let Some(emitter_pos) = backend.voice_position(vh) {
                let sight = physics.check_sightline(listener_pos, emitter_pos);
                let occ = if sight.clear { 0.0 } else { 0.85 };
                results.push((vh, occ));
            }
        }
        backend.update_occlusion_and_zones(&results, active_reverb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_synth_presets_are_deterministic_and_finite() {
        for preset in [
            SynthPreset::StoneThud,
            SynthPreset::LaserZap,
            SynthPreset::Footstep,
            SynthPreset::Explosion,
            SynthPreset::PortalHum,
            SynthPreset::DashWhoosh,
            SynthPreset::MetalClang,
            SynthPreset::AmbientWind,
        ] {
            let a = synthesize_preset_frames(preset, 44_100);
            let b = synthesize_preset_frames(preset, 44_100);
            assert!(!a.is_empty());
            assert_eq!(a, b, "synth preset {preset:?} must be 100% deterministic");
            assert!(a.iter().all(|f| f.left.is_finite() && f.right.is_finite()));
        }
    }

    #[test]
    fn multi_pie_focus_router_mutes_unfocused_windows_and_advances_virtual_voices() {
        let mut router = MultiPieAudioFocusRouter::new("pie-client-0");
        router.register_instance("pie-client-0", Box::new(NullAudioBackend::new()));
        router.register_instance("pie-client-1", Box::new(NullAudioBackend::new()));
        router.register_instance("pie-client-2", Box::new(NullAudioBackend::new()));
        router.register_instance("pie-client-3", Box::new(NullAudioBackend::new()));

        assert_eq!(router.backend("pie-client-0").unwrap().master_gain(), 1.0);
        assert_eq!(router.backend("pie-client-1").unwrap().master_gain(), 0.0);
        assert_eq!(router.backend("pie-client-2").unwrap().master_gain(), 0.0);
        assert_eq!(router.backend("pie-client-3").unwrap().master_gain(), 0.0);

        // Spawn looping portal hum on unfocused pie-client-2
        let loop_h = router.backend_mut("pie-client-2").unwrap().play_spatial(
            None,
            None,
            SynthPreset::PortalHum,
            SpatialVoiceParams {
                position: Vec3::new(4.0, 1.0, -8.0),
                looping: true,
                ..SpatialVoiceParams::default()
            },
        );
        assert_ne!(loop_h, VoiceHandle::INVALID);
        router
            .backend_mut("pie-client-2")
            .unwrap()
            .step_virtual_clock(1.0);
        assert_eq!(
            router.backend("pie-client-2").unwrap().active_voice_count(),
            1
        );

        // Set distinct non-origin listener poses per PIE client and verify focus switch preserves them!
        let c0_pose = AudioTransform {
            position: Vec3::new(12.0, 1.7, -4.0),
            rotation: Quat::from_rotation_y(0.5),
            velocity: Vec3::ZERO,
        };
        let c2_pose = AudioTransform {
            position: Vec3::new(-9.5, 3.2, 14.0),
            rotation: Quat::from_rotation_y(-1.1),
            velocity: Vec3::new(1.0, 0.0, 0.0),
        };
        router.update_instance_listener("pie-client-0", c0_pose);
        router.update_instance_listener("pie-client-2", c2_pose);

        // Switch OS window focus to pie-client-2 -> instant 1.0 gain, pie-client-0 muted to 0.0, poses intact!
        router.set_focused_instance("pie-client-2");
        assert_eq!(router.backend("pie-client-0").unwrap().master_gain(), 0.0);
        assert_eq!(router.backend("pie-client-2").unwrap().master_gain(), 1.0);
        assert_eq!(router.backend("pie-client-0").unwrap().listener_pose(), c0_pose);
        assert_eq!(router.backend("pie-client-2").unwrap().listener_pose(), c2_pose);
    }

    #[test]
    fn kira_backend_headless_safe_and_occlusion_cutoff_monotonic() {
        let mut backend = KiraAudioBackend::new_or_fallback();
        backend.set_listener(
            AudioTransform {
                position: Vec3::new(0.0, 1.7, 0.0),
                rotation: Quat::IDENTITY,
                velocity: Vec3::ZERO,
            },
            0.85,
        );
        let vh = backend.play_spatial(
            None,
            None,
            SynthPreset::LaserZap,
            SpatialVoiceParams {
                position: Vec3::new(0.0, 1.5, -6.0),
                ..SpatialVoiceParams::default()
            },
        );
        assert_ne!(vh, VoiceHandle::INVALID);
        assert_eq!(backend.active_voice_count(), 1);

        let clear_hz = occlusion_to_cutoff_hz(0.0);
        let half_hz = occlusion_to_cutoff_hz(0.5);
        let wall_hz = occlusion_to_cutoff_hz(1.0);
        assert!(clear_hz > half_hz && half_hz > wall_hz);
        assert!((wall_hz - 650.0).abs() < 1.0);

        backend.update_occlusion_and_zones(
            &[(vh, 0.9)],
            Some(ReverbSpec {
                preset: ReverbPreset::Courtyard,
                wet_mix: 0.25,
                wall_absorption: 0.4,
            }),
        );
        backend.stop_voice(vh);
        assert_eq!(backend.active_voice_count(), 0);
    }
}
