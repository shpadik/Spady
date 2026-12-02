//! World storage layer for Spady, a standalone Bedrock client.
//!
//! This crate owns exactly one job: open a Minecraft Bedrock world's LevelDB
//! read-only, decode its subchunk records into materialized block-state palettes
//! and a dense block grid per storage layer, and greedy-mesh those grids into
//! vertex/index geometry (see [`mesh`]).
//!
//! It contains no renderer, networking, or input code: meshes are plain memory,
//! not GPU buffers. It deliberately exposes no handle to the database, so no
//! write, flush, compaction, or repair operation is reachable from outside.
//!
//! Block grids follow Bedrock's XZY order, `index = x * 256 + z * 16 + y`.
//!
//! # Record keys
//!
//! A Bedrock chunk key is `[x i32][z i32][tag byte][y i8]` for the overworld and
//! `[x i32][z i32][dimension i32][tag byte][y i8]` for other dimensions, all
//! little-endian. The `0x2f` subchunk tag therefore sits at byte 8, not byte 0,
//! so streaming seeks the eight-byte X/Z prefix and filters record shapes.
//! Only the legacy [`load_world`] tool scans all keys. Only overworld records are read,
//! because decoded subchunks carry no dimension.

use std::error::Error;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bedrock_leveldb::{
    CachePolicy, ChunkKey, ChunkRecordTag, Db, Dimension, OpenOptions, ReadOptions, VisitorControl,
};

/// Bedrock DB key tag for a subchunk record (`SubChunkPrefix`).
pub const SUBCHUNK_PREFIX: u8 = 0x2f;

/// Width of an overworld subchunk key:
/// `i32` x + `i32` z + 1 tag byte + `i8` subchunk index.
pub const SUBCHUNK_KEY_LEN: usize = 10;

/// Edge length of a subchunk, in blocks.
pub const BLOCK_EXTENT: usize = 16;

/// Blocks in one 16x16x16 subchunk.
pub const BLOCKS_PER_SUBCHUNK: usize = BLOCK_EXTENT * BLOCK_EXTENT * BLOCK_EXTENT;

/// Block ID of air: the one ID that produces no geometry.
pub const AIR_BLOCK_ID: u16 = 0;

/// Block ID of water: meshed as a translucent block, so faces behind it survive.
pub const WATER_BLOCK_ID: u16 = 4;

/// Block ID emitted for a palette entry whose name is not in the hardcoded
/// table, and therefore cannot be identified yet.
pub const UNMAPPED_BLOCK_ID: u16 = 0xFFFF;

/// Version byte of the explicit empty-subchunk marker record.
const EMPTY_MARKER_VERSION: u8 = 0x00;

/// Flag byte values in `bits << 1 | palette_type` that Bedrock emits.
///
/// The bit widths are not a contiguous range: 7, and anything above 16, are
/// never produced by the game.
const VALID_BIT_WIDTHS: [u8; 8] = [1, 2, 3, 4, 5, 6, 8, 16];

/// Hardcoded block-state name to block ID table for this step.
///
/// Step 2.6 replaces this with the game's real block registry; until then it is
/// only wide enough to prove that names are being read correctly.
const BLOCK_IDS: &[(&str, u16)] = &[
    ("minecraft:air", AIR_BLOCK_ID),
    ("minecraft:stone", 1),
    ("minecraft:dirt", 2),
    ("minecraft:grass_block", 3),
    ("minecraft:water", WATER_BLOCK_ID),
];

/// Deepest NBT nesting the walker will follow before declaring a palette
/// malformed. Real palette entries nest two compounds deep ("entry" and
/// "states"); the cap only exists so an adversarial record cannot overflow the
/// stack by nesting thousands of compounds in a few kilobytes.
const MAX_NBT_DEPTH: usize = 32;

// NBT tag ids understood by the palette walker.
const TAG_END: u8 = 0;
const TAG_BYTE: u8 = 1;
const TAG_SHORT: u8 = 2;
const TAG_INT: u8 = 3;
const TAG_LONG: u8 = 4;
const TAG_FLOAT: u8 = 5;
const TAG_DOUBLE: u8 = 6;
const TAG_BYTE_ARRAY: u8 = 7;
const TAG_STRING: u8 = 8;
const TAG_LIST: u8 = 9;
const TAG_COMPOUND: u8 = 10;
const TAG_INT_ARRAY: u8 = 11;
const TAG_LONG_ARRAY: u8 = 12;

pub mod mesh;

pub use mesh::{mesh_chunk, mesh_layer, mesh_world, ChunkMesh, Mesh, MeshVertex, WorldMesh};

/// Storage statistics gathered from a world database.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorldStats {
    /// Number of overworld subchunk records stored in the database.
    pub subchunk_count: usize,
    /// Wall-clock time for path resolution, database opening and WAL replay,
    /// before the single decoding scan.
    pub duration_ms: u128,
    /// Blocks in every successfully decoded non-empty subchunk (4096 each).
    pub decoded_blocks: u64,
    /// Legacy header-pass timing, now zero: headers/palettes decode together.
    pub decode_ms: u128,
    /// Subchunk records whose structure or palettes could not be parsed.
    pub decode_errors: usize,
    /// Sum of readable layer counts on supported v8/v9 records, including
    /// records whose palette later fails validation.
    pub layers_total: usize,
    /// Storage layers actually materialized into a palette and a block grid.
    ///
    /// `layers_parsed < layers_total` means palette materialization failed.
    /// A malformed record is never partially materialized.
    pub layers_parsed: usize,
    /// Palette entries whose name is not in the hardcoded ID table, counted
    /// once per palette slot (referenced by a block or not).
    pub unmapped_block_states: usize,
    /// Wall-clock time for the single scan and materialization of all layers.
    pub palette_ms: u128,
}

/// Why a subchunk value could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubchunkParseError {
    /// The record is too short to hold the header it claims.
    TooShort { len: usize },
    /// The version byte is not a layout this step understands.
    UnknownVersion(u8),
    /// The palette's NBT could not be walked.
    PaletteMalformed { offset: usize },
    /// The bit-packed index array does not fit in the record.
    StorageTruncated { expected: usize, actual: usize },
    /// A block's palette index points past the end of its layer's palette.
    PaletteIndexOutOfRange { index: usize, palette_len: usize },
}

impl fmt::Display for SubchunkParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { len } => {
                write!(
                    f,
                    "subchunk record is {len} bytes, too short for its header"
                )
            }
            Self::UnknownVersion(version) => {
                write!(f, "unsupported subchunk version {version}")
            }
            Self::PaletteMalformed { offset } => {
                write!(f, "malformed palette NBT at byte {offset}")
            }
            Self::StorageTruncated { expected, actual } => write!(
                f,
                "subchunk storage needs {expected} bytes but only {actual} are present"
            ),
            Self::PaletteIndexOutOfRange { index, palette_len } => write!(
                f,
                "block palette index {index} is outside a palette of {palette_len} entries"
            ),
        }
    }
}

impl Error for SubchunkParseError {}

/// Structural header of one subchunk value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubchunkHeader {
    /// Record version byte (8 or 9 for the paletted layouts).
    pub version: u8,
    /// Number of storage layers in the record. `0` for the version-0 empty
    /// marker, which carries no count byte.
    ///
    /// Note: in v9 records the *next* byte is the signed subchunk Y index; it
    /// duplicates the key's index byte and is skipped by this layer.
    pub layer_count: u8,
    /// Bits per palette index of the *first* layer; 0 means a uniform layer with
    /// no index array.
    pub bits_per_index: u8,
    /// Bytes occupied by the first layer's palette section (count field plus NBT
    /// compounds).
    pub palette_bytes: usize,
    /// Number of 32-bit index words in the first storage layer.
    pub storage_word_count: usize,
    /// Whether the record marks an empty subchunk (no blocks to count).
    pub is_empty: bool,
}

/// One block state as stored in a subchunk palette.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockState {
    /// Block state name, e.g. `minecraft:stone`.
    pub name: String,
    /// Block state version the game wrote into the palette.
    pub version: i32,
    /// Block properties in the order the palette stored them.
    ///
    /// Only `Byte` and `Int` values are materialized; states of other NBT types
    /// (the occasional string-valued property) are skipped, not treated as an
    /// error. Step 2.6 needs the wider type set.
    pub states: Vec<(String, StateValue)>,
}

/// A block-state property value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateValue {
    /// A `TAG_Byte` property, e.g. `"age": 3`.
    Byte(i8),
    /// A `TAG_Int` property.
    Int(i32),
}

/// One materialized storage layer of a subchunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubchunkLayer {
    /// Bits per palette index; 0 means a uniform layer with no index array.
    pub bits_per_index: u8,
    /// Palette encoding: 0 for an explicit NBT count, 1 for a varint count of
    /// runtime ids.
    pub palette_type: u8,
    /// The layer's block states, in index order.
    pub palette: Vec<BlockState>,
    /// Dense 16x16x16 grid of hardcoded block IDs, one per block.
    ///
    /// Entries are [`UNMAPPED_BLOCK_ID`] where the palette named a block this
    /// step has no ID for.
    pub block_grid: Vec<u16>,
}

/// All storage layers of one subchunk, materialized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubchunkPalettes {
    /// Layers in storage order. Empty for an empty-subchunk marker, and for a
    /// paletted record whose layer count is 0.
    pub layers: Vec<SubchunkLayer>,
}

/// One non-empty subchunk together with the chunk coordinates it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkData {
    /// Chunk X coordinate from the record key.
    pub x: i32,
    /// Chunk Z coordinate from the record key.
    pub z: i32,
    /// Subchunk Y index from the record key; world Y starts at `index * 16`.
    pub index: i8,
    /// The subchunk's storage layers, in storage order.
    pub layers: Vec<SubchunkLayer>,
}

/// A loaded world: its statistics and its decoded subchunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpadyWorld {
    /// Counts and timings gathered while loading.
    pub stats: WorldStats,
    /// Every subchunk that decoded into at least one layer. Empty-subchunk
    /// markers are not included, so `chunks.len() <= stats.subchunk_count`.
    pub chunks: Vec<ChunkData>,
}

/// Opens the world at `path` read-only and materializes in one pass
/// every layer's block states and block grid.
///
/// Scan cost is a full key scan rather than a prefix scan, because a chunk key
/// starts with its coordinates and the record tag sits at byte 8.
///
/// `path` is the world folder (the one containing `db/`); a path pointing
/// directly at the database directory is also accepted.
///
/// The database is always opened with [`OpenOptions::read_only`], so opening a
/// live world can never recover, compact, or flush it.
pub fn load_world(path: &Path) -> Result<SpadyWorld, Box<dyn Error>> {
    let started = Instant::now();
    let db_dir = resolve_db_dir(path)?;

    let options = OpenOptions {
        read_only: true,
        create_if_missing: false,
        error_if_exists: false,
        ..OpenOptions::default()
    };
    // Guard rail: a writable open could trigger recovery or compaction and
    // modify the player's world, which Spady must never do.
    assert!(options.read_only, "spady-world must open worlds read-only");

    let db = Db::open(&db_dir, options)?;

    let duration_ms = started.elapsed().as_millis();
    let decode_started = Instant::now();
    let mut world = SpadyWorld {
        stats: WorldStats::default(),
        chunks: Vec::new(),
    };
    db.for_each_entry_ref(ReadOptions::default(), |entry| {
        accumulate_record(&mut world, entry.key.as_bytes(), entry.value.as_bytes());
        Ok(VisitorControl::Continue)
    })?;
    world.stats.duration_ms = duration_ms;
    world.stats.palette_ms = decode_started.elapsed().as_millis();
    Ok(world)
}

/// Accounts for and decodes a record exactly once. Bad records count as errors,
/// never as air: callers can distinguish an unreadable column from an absent one.
fn accumulate_record(world: &mut SpadyWorld, key: &[u8], bytes: &[u8]) {
    let Some((x, z, index)) = subchunk_coords(key) else {
        return;
    };
    world.stats.subchunk_count += 1;
    if matches!(bytes.first(), Some(8 | 9)) {
        world.stats.layers_total += bytes.get(1).copied().unwrap_or(0) as usize;
    }
    match decode_subchunk_palettes(bytes) {
        Ok(palettes) => {
            world.stats.layers_parsed += palettes.layers.len();
            if !palettes.layers.is_empty() {
                world.stats.decoded_blocks += BLOCKS_PER_SUBCHUNK as u64;
                for layer in &palettes.layers {
                    world.stats.unmapped_block_states += layer
                        .palette
                        .iter()
                        .filter(|state| map_block_state_name(&state.name) == UNMAPPED_BLOCK_ID)
                        .count();
                }
                world.chunks.push(ChunkData {
                    x,
                    z,
                    index,
                    layers: palettes.layers,
                });
            }
        }
        Err(_) => world.stats.decode_errors += 1,
    }
}

/// One read-only database handle, shared by streaming workers. Opening does not
/// enumerate world keys; a column seek touches only its coordinate prefix.
/// No writable database operations are exposed by this type.
pub struct WorldReader {
    db: Db,
    world_dir: PathBuf,
}

impl WorldReader {
    /// Opens either a world directory or its `db` child without recovery/writes.
    pub fn open(path: &Path) -> Result<Self, Box<dyn Error>> {
        let db_dir = resolve_db_dir(path)?;
        let options = OpenOptions {
            read_only: true,
            create_if_missing: false,
            error_if_exists: false,
            ..OpenOptions::default()
        };
        assert!(options.read_only, "spady-world must open worlds read-only");
        Ok(Self {
            db: Db::open(&db_dir, options)?,
            world_dir: db_dir.parent().unwrap_or(path).to_path_buf(),
        })
    }

    /// Reads and decodes only overworld subchunks under the eight-byte X/Z
    /// prefix. Dimension-tagged and non-subchunk records are excluded.
    pub fn read_column(&self, x: i32, z: i32) -> Result<SpadyWorld, Box<dyn Error>> {
        self.read_column_timed(x, z).map(|(world, _, _)| world)
    }

    /// Like [`Self::read_column`], separating database traversal from decoding
    /// for streaming telemetry. Decoder duration is subtracted from wall time.
    pub fn read_column_timed(
        &self,
        x: i32,
        z: i32,
    ) -> Result<(SpadyWorld, std::time::Duration, std::time::Duration), Box<dyn Error>> {
        let started = Instant::now();
        let mut decode = std::time::Duration::ZERO;
        let mut prefix = [0; 8];
        prefix[..4].copy_from_slice(&x.to_le_bytes());
        prefix[4..].copy_from_slice(&z.to_le_bytes());
        let mut world = SpadyWorld {
            stats: WorldStats::default(),
            chunks: Vec::new(),
        };
        self.db.for_each_prefix_ref(
            &prefix,
            ReadOptions {
                cache_policy: CachePolicy::Use,
                ..ReadOptions::default()
            },
            |entry| {
                let start = Instant::now();
                accumulate_record(&mut world, entry.key.as_bytes(), entry.value.as_bytes());
                decode += start.elapsed();
                Ok(VisitorControl::Continue)
            },
        )?;
        if world.stats.decode_errors != 0 {
            return Err(
                io::Error::new(io::ErrorKind::InvalidData, "malformed subchunk in column").into(),
            );
        }
        Ok((world, started.elapsed().saturating_sub(decode), decode))
    }

    /// Batched point-get alternative for reproducible seek benchmarks. Every
    /// possible signed subchunk index is checked, not just today's -4..19 range.
    pub fn read_column_point_gets(&self, x: i32, z: i32) -> Result<SpadyWorld, Box<dyn Error>> {
        let mut key = [0; 10];
        key[..4].copy_from_slice(&x.to_le_bytes());
        key[4..8].copy_from_slice(&z.to_le_bytes());
        key[8] = SUBCHUNK_PREFIX;
        let mut world = SpadyWorld {
            stats: WorldStats::default(),
            chunks: Vec::new(),
        };
        let keys: Vec<_> = (i8::MIN..=i8::MAX)
            .map(|y| {
                key[9] = y as u8;
                key.to_vec().into()
            })
            .collect();
        let values = self.db.get_many_owned(
            keys,
            ReadOptions {
                cache_policy: CachePolicy::Use,
                ..ReadOptions::default()
            },
        )?;
        for (y, value) in (i8::MIN..=i8::MAX).zip(values) {
            key[9] = y as u8;
            if let Some(value) = value {
                accumulate_record(&mut world, &key, &value);
            }
        }
        if world.stats.decode_errors != 0 {
            return Err(
                io::Error::new(io::ErrorKind::InvalidData, "malformed subchunk in column").into(),
            );
        }
        Ok(world)
    }

    /// Finds a spawn without scanning: the saved local player, then level.dat,
    /// then the origin. Invalid or non-finite coordinates use the next fallback.
    pub fn spawn_position(&self) -> [f32; 3] {
        if let Ok(Some(bytes)) = self.db.get(b"~local_player") {
            if let Some(pos) = parse_player_position(&bytes) {
                return pos;
            }
        }
        std::fs::read(self.world_dir.join("level.dat"))
            .ok()
            .and_then(|bytes| parse_level_spawn(&bytes))
            .unwrap_or([0.0, 80.0, 0.0])
    }
}

/// Visits root compound tags only, so an inventory item's nested `Pos` or
/// `SpawnX` cannot override the player/world record. Existing bounded NBT
/// skipping validates unknown fields without allocating their contents.
fn root_tags(bytes: &[u8], mut visit: impl FnMut(u8, &str, usize)) -> Option<()> {
    if *bytes.first()? != TAG_COMPOUND {
        return None;
    }
    let (_, mut cursor) = read_nbt_string(bytes, 1).ok()?;
    loop {
        let tag = *bytes.get(cursor)?;
        if tag == TAG_END {
            return Some(());
        }
        let (name, payload) = read_nbt_string(bytes, cursor + 1).ok()?;
        let next = skip_payload_depth(bytes, payload, tag, 0).ok()?;
        visit(tag, &name, payload);
        cursor = next;
    }
}

/// Parses Bedrock's little-endian NBT `Pos` list of exactly three floats.
#[must_use]
pub fn parse_player_position(bytes: &[u8]) -> Option<[f32; 3]> {
    let mut position = None;
    root_tags(bytes, |tag, name, p| {
        if tag == TAG_LIST
            && name == "Pos"
            && bytes[p] == TAG_FLOAT
            && read_u32(bytes, p + 1).ok() == Some(3)
        {
            let pos =
                std::array::from_fn(|i| f32::from_bits(read_u32(bytes, p + 5 + i * 4).unwrap()));
            if valid_position(pos) {
                position = Some(pos);
            }
        }
    })?;
    position
}

/// Parses level.dat's eight-byte header followed by little-endian root NBT.
#[must_use]
pub fn parse_level_spawn(bytes: &[u8]) -> Option<[f32; 3]> {
    let bytes = bytes.get(8..)?;
    let mut coordinates = [None; 3];
    root_tags(bytes, |tag, name, p| {
        if tag == TAG_INT {
            if let Some(i) = ["SpawnX", "SpawnY", "SpawnZ"]
                .iter()
                .position(|&n| n == name)
            {
                coordinates[i] = read_u32(bytes, p).ok().map(|v| v as i32 as f32);
            }
        }
    })?;
    let pos = [coordinates[0]?, coordinates[1]?, coordinates[2]?];
    valid_position(pos).then_some(pos)
}

fn valid_position(pos: [f32; 3]) -> bool {
    pos.iter().all(|v| v.is_finite() && v.abs() < 30_000_000.0)
}

/// Parses an overworld subchunk key into `(chunk x, chunk z, subchunk index)`.
///
/// Returns `None` for every other record shape, including dimension-tagged
/// subchunks (Nether, End), which `ChunkData` cannot represent.
fn subchunk_coords(key: &[u8]) -> Option<(i32, i32, i8)> {
    if key.len() != SUBCHUNK_KEY_LEN || key[8] != SUBCHUNK_PREFIX {
        return None;
    }
    let parsed = ChunkKey::parse(key)?;
    if parsed.tag != ChunkRecordTag::SubChunkPrefix
        || !matches!(parsed.dimension, Dimension::Overworld)
    {
        return None;
    }
    Some((
        parsed.coordinates.x,
        parsed.coordinates.z,
        parsed.subchunk?.raw(),
    ))
}

/// Parses the structural header of one subchunk value.
///
/// Pure: reads only `bytes` and never touches the database. Laid out as
/// `[version][layer_count][y (v9 only)][bits << 1 | palette_type][words]
/// [palette_count][palette compounds]`, all little-endian. Only the first
/// layer's layout is described; [`decode_subchunk_palettes`] walks them all.
pub fn decode_subchunk_header(bytes: &[u8]) -> Result<SubchunkHeader, SubchunkParseError> {
    let input_len = bytes.len();
    let header = decode_subchunk_header_inner(bytes)?;
    // Guard rail: decoding must not mutate its input. A future signature change
    // to `&mut [u8]` would trip this assertion instead of silently rewriting
    // world data.
    debug_assert_eq!(
        bytes.len(),
        input_len,
        "decode_subchunk_header must not mutate its input"
    );
    Ok(header)
}

fn decode_subchunk_header_inner(bytes: &[u8]) -> Result<SubchunkHeader, SubchunkParseError> {
    let Some(&version) = bytes.first() else {
        return Err(SubchunkParseError::TooShort { len: 0 });
    };

    // Explicit empty marker: a version-0 record with no payload at all.
    if version == EMPTY_MARKER_VERSION && bytes.len() == 1 {
        return Ok(SubchunkHeader {
            version,
            layer_count: 0,
            bits_per_index: 0,
            palette_bytes: 0,
            storage_word_count: 0,
            is_empty: true,
        });
    }

    if version != 8 && version != 9 {
        return Err(SubchunkParseError::UnknownVersion(version));
    }

    let mut cursor = 1;
    let layer_count = read_u8(bytes, cursor)?;
    cursor += 1;
    if version == 9 {
        // Signed subchunk Y index; redundant with the key's index byte.
        let _y_index = read_u8(bytes, cursor)? as i8;
        cursor += 1;
    }

    if layer_count == 0 {
        return Ok(SubchunkHeader {
            version,
            layer_count,
            bits_per_index: 0,
            palette_bytes: 0,
            storage_word_count: 0,
            is_empty: true,
        });
    }

    let layer_header_offset = cursor;
    let layer_header = read_u8(bytes, cursor)?;
    cursor += 1;

    let bits_per_index = layer_header >> 1;
    let palette_type = layer_header & 1;

    // Uniform layer: no index words and no count field, exactly one palette
    // entry follows the header directly.
    if bits_per_index == 0 {
        let palette_start = cursor;
        cursor = skip_nbt_compound(bytes, cursor)?;
        return Ok(SubchunkHeader {
            version,
            layer_count,
            bits_per_index,
            palette_bytes: cursor - palette_start,
            storage_word_count: 0,
            is_empty: false,
        });
    }

    // Words hold `floor(32 / bits)` indices, with any remainder as padding, so
    // 3/5/6-bit layers use more words than `ceil(4096 * bits / 32)` implies.
    let Some(storage_word_count) = words_for_bits(bits_per_index) else {
        return Err(SubchunkParseError::PaletteMalformed {
            offset: layer_header_offset,
        });
    };
    let storage_bytes = storage_word_count * 4;
    let available = bytes.len().saturating_sub(cursor);
    if available < storage_bytes {
        return Err(SubchunkParseError::StorageTruncated {
            expected: storage_bytes,
            actual: available,
        });
    }
    cursor += storage_bytes;

    let palette_start = cursor;
    let (palette_count, next) = read_palette_count(bytes, cursor, palette_type)?;
    cursor = next;
    for _ in 0..palette_count {
        cursor = skip_nbt_compound(bytes, cursor)?;
    }

    Ok(SubchunkHeader {
        version,
        layer_count,
        bits_per_index,
        palette_bytes: cursor - palette_start,
        storage_word_count,
        is_empty: false,
    })
}

/// Decodes every storage layer of one subchunk value into block states and a
/// dense block grid.
///
/// Pure: reads only `bytes` and never touches the database. Multi-layer records
/// are decoded layer by layer, so a waterlogged block yields a solid layer plus
/// a fluid layer.
pub fn decode_subchunk_palettes(bytes: &[u8]) -> Result<SubchunkPalettes, SubchunkParseError> {
    let Some(&version) = bytes.first() else {
        return Err(SubchunkParseError::TooShort { len: 0 });
    };

    if version == EMPTY_MARKER_VERSION && bytes.len() == 1 {
        return Ok(SubchunkPalettes { layers: Vec::new() });
    }

    if version != 8 && version != 9 {
        return Err(SubchunkParseError::UnknownVersion(version));
    }

    let layer_count = read_u8(bytes, 1)?;
    let mut cursor = 2;
    if version == 9 {
        // Signed subchunk Y index; redundant with the key's index byte.
        let _y_index = read_u8(bytes, cursor)? as i8;
        cursor += 1;
    }

    let mut layers = Vec::with_capacity(usize::from(layer_count));
    for _ in 0..layer_count {
        let (layer, next) = decode_layer(bytes, cursor)?;
        layers.push(layer);
        cursor = next;
    }

    Ok(SubchunkPalettes { layers })
}

/// Decodes one storage layer starting at its `bits << 1 | palette_type` byte,
/// returning the layer and the offset just past it.
fn decode_layer(bytes: &[u8], offset: usize) -> Result<(SubchunkLayer, usize), SubchunkParseError> {
    let header_offset = offset;
    let header = read_u8(bytes, offset)?;
    let bits_per_index = header >> 1;
    let palette_type = header & 1;
    let mut cursor = offset + 1;

    // Uniform layer: one palette entry, no index array, every block uses it.
    if bits_per_index == 0 {
        let (state, next) = read_palette_entry(bytes, cursor)?;
        let block_grid = vec![map_block_state_name(&state.name); BLOCKS_PER_SUBCHUNK];
        let layer = SubchunkLayer {
            bits_per_index,
            palette_type,
            palette: vec![state],
            block_grid,
        };
        return Ok((layer, next));
    }

    let Some(storage_word_count) = words_for_bits(bits_per_index) else {
        return Err(SubchunkParseError::PaletteMalformed {
            offset: header_offset,
        });
    };
    let storage_bytes = storage_word_count * 4;
    let available = bytes.len().saturating_sub(cursor);
    if available < storage_bytes {
        return Err(SubchunkParseError::StorageTruncated {
            expected: storage_bytes,
            actual: available,
        });
    }
    let words_start = cursor;
    cursor += storage_bytes;

    let (palette_count, next) = read_palette_count(bytes, cursor, palette_type)?;
    cursor = next;

    // No `with_capacity(palette_count)`: the count is attacker-controlled and is
    // validated only by the reads below, which fail as soon as the record runs
    // out of bytes.
    let mut palette = Vec::new();
    for _ in 0..palette_count {
        let (state, next) = read_palette_entry(bytes, cursor)?;
        palette.push(state);
        cursor = next;
    }

    if palette.is_empty() {
        // A paletted layer with no entries cannot describe a single block.
        return Err(SubchunkParseError::PaletteMalformed {
            offset: words_start,
        });
    }

    let ids: Vec<_> = palette
        .iter()
        .map(|state| map_block_state_name(&state.name))
        .collect();
    let indices_per_word = 32 / usize::from(bits_per_index);
    let mask = (1_u32 << bits_per_index) - 1;
    let mut block_grid = Vec::with_capacity(BLOCKS_PER_SUBCHUNK);
    for block in 0..BLOCKS_PER_SUBCHUNK {
        let word_offset = words_start + (block / indices_per_word) * 4;
        let slot = block % indices_per_word;
        let word = read_u32(bytes, word_offset)?;
        let index = ((word >> (slot * usize::from(bits_per_index))) & mask) as usize;
        let Some(&id) = ids.get(index) else {
            return Err(SubchunkParseError::PaletteIndexOutOfRange {
                index,
                palette_len: palette.len(),
            });
        };
        block_grid.push(id);
    }

    let layer = SubchunkLayer {
        bits_per_index,
        palette_type,
        palette,
        block_grid,
    };
    Ok((layer, cursor))
}

/// Index words in a palette index array of `bits` per index, or `None` if
/// `bits` is not a width Bedrock emits.
fn words_for_bits(bits: u8) -> Option<usize> {
    if !VALID_BIT_WIDTHS.contains(&bits) {
        return None;
    }
    let indices_per_word = 32 / usize::from(bits);
    Some(BLOCKS_PER_SUBCHUNK.div_ceil(indices_per_word))
}

/// Reads a layer's palette entry count: a varint of runtime ids for palette type
/// 1, otherwise an explicit little-endian `i32`.
fn read_palette_count(
    bytes: &[u8],
    offset: usize,
    palette_type: u8,
) -> Result<(usize, usize), SubchunkParseError> {
    if palette_type == 1 {
        read_zigzag_varint(bytes, offset)
    } else {
        let count = usize::try_from(read_i32(bytes, offset)?)
            .map_err(|_| SubchunkParseError::PaletteMalformed { offset })?;
        Ok((count, offset + 4))
    }
}

/// Reads one named palette compound into a [`BlockState`], returning it and the
/// offset just past it.
fn read_palette_entry(
    bytes: &[u8],
    offset: usize,
) -> Result<(BlockState, usize), SubchunkParseError> {
    let (tag_id, _name, payload) = read_named_tag(bytes, offset)?;
    if tag_id != TAG_COMPOUND {
        return Err(SubchunkParseError::PaletteMalformed { offset });
    }
    read_block_state_body(bytes, payload, 0)
}

/// Reads a palette entry's compound body: `{name: String, version: Int,
/// states: Compound}`.
fn read_block_state_body(
    bytes: &[u8],
    offset: usize,
    depth: usize,
) -> Result<(BlockState, usize), SubchunkParseError> {
    if depth > MAX_NBT_DEPTH {
        return Err(SubchunkParseError::PaletteMalformed { offset });
    }

    let mut cursor = offset;
    let mut name: Option<String> = None;
    let mut version = 0_i32;
    let mut states = Vec::new();
    loop {
        let tag_id = read_u8(bytes, cursor)?;
        if tag_id == TAG_END {
            cursor += 1;
            break;
        }
        let (tag_id, key, payload) = read_named_tag(bytes, cursor)?;
        match (tag_id, key.as_str()) {
            (TAG_STRING, "name") => {
                let (value, next) = read_nbt_string(bytes, payload)?;
                name = Some(value);
                cursor = next;
            }
            (TAG_INT, "version") => {
                version = read_i32(bytes, payload)?;
                cursor = payload + 4;
            }
            (TAG_COMPOUND, "states") => {
                let (properties, next) = read_state_compound(bytes, payload, depth + 1)?;
                states = properties;
                cursor = next;
            }
            // Unknown keys and unsupported value types are skipped rather than
            // rejected: the palette is still usable without them.
            _ => cursor = skip_payload_depth(bytes, payload, tag_id, depth + 1)?,
        }
    }

    let Some(name) = name else {
        // A palette entry without a name cannot be identified at all.
        return Err(SubchunkParseError::PaletteMalformed { offset });
    };

    Ok((
        BlockState {
            name,
            version,
            states,
        },
        cursor,
    ))
}

/// Reads a `states` compound into materialized `(key, value)` pairs.
///
/// Byte and Int values are recorded; other value types are skipped so that a
/// string property does not hide the rest of the state.
fn read_state_compound(
    bytes: &[u8],
    offset: usize,
    depth: usize,
) -> Result<(Vec<(String, StateValue)>, usize), SubchunkParseError> {
    if depth > MAX_NBT_DEPTH {
        return Err(SubchunkParseError::PaletteMalformed { offset });
    }

    let mut cursor = offset;
    let mut properties = Vec::new();
    loop {
        let tag_id = read_u8(bytes, cursor)?;
        if tag_id == TAG_END {
            cursor += 1;
            break;
        }
        let (tag_id, key, payload) = read_named_tag(bytes, cursor)?;
        match tag_id {
            TAG_BYTE => {
                properties.push((key, StateValue::Byte(read_u8(bytes, payload)? as i8)));
                cursor = payload + 1;
            }
            TAG_INT => {
                properties.push((key, StateValue::Int(read_i32(bytes, payload)?)));
                cursor = payload + 4;
            }
            _ => cursor = skip_payload_depth(bytes, payload, tag_id, depth + 1)?,
        }
    }

    Ok((properties, cursor))
}

/// Splits a named tag at `offset` into `(tag_id, key, payload offset)`.
fn read_named_tag(bytes: &[u8], offset: usize) -> Result<(u8, String, usize), SubchunkParseError> {
    let tag_id = read_u8(bytes, offset)?;
    if tag_id == TAG_END {
        return Ok((TAG_END, String::new(), offset + 1));
    }
    let name_len = usize::from(read_u16(bytes, offset + 1)?);
    let start = offset + 3;
    let end = checked_advance(bytes, start, name_len)?;
    // Keys are ASCII in practice; lossy decoding only affects corrupt records,
    // where an unrecognized key is skipped anyway.
    let key = String::from_utf8_lossy(&bytes[start..end]).into_owned();
    Ok((tag_id, key, end))
}

/// Reads a `TAG_String` payload, returning the text and the offset past it.
fn read_nbt_string(bytes: &[u8], offset: usize) -> Result<(String, usize), SubchunkParseError> {
    let len = usize::from(read_u16(bytes, offset)?);
    let start = offset + 2;
    let end = checked_advance(bytes, start, len)?;
    Ok((
        String::from_utf8_lossy(&bytes[start..end]).into_owned(),
        end,
    ))
}

/// Maps a block-state name to its hardcoded ID, or [`UNMAPPED_BLOCK_ID`].
fn map_block_state_name(name: &str) -> u16 {
    BLOCK_IDS
        .iter()
        .find(|(known, _)| *known == name)
        .map_or(UNMAPPED_BLOCK_ID, |&(_, id)| id)
}

/// Skips one named NBT compound and returns the offset just past it.
fn skip_nbt_compound(bytes: &[u8], offset: usize) -> Result<usize, SubchunkParseError> {
    skip_nbt_compound_depth(bytes, offset, 0)
}

fn skip_nbt_compound_depth(
    bytes: &[u8],
    offset: usize,
    depth: usize,
) -> Result<usize, SubchunkParseError> {
    if read_u8(bytes, offset)? != TAG_COMPOUND {
        return Err(SubchunkParseError::PaletteMalformed { offset });
    }
    skip_named_payload_depth(bytes, offset, depth)
}

/// Skips a named tag (id + name + payload) starting at `offset`.
fn skip_named_payload_depth(
    bytes: &[u8],
    offset: usize,
    depth: usize,
) -> Result<usize, SubchunkParseError> {
    let tag_id = read_u8(bytes, offset)?;
    let mut cursor = offset + 1;
    if tag_id == TAG_END {
        return Ok(cursor);
    }
    let name_len = usize::from(read_u16(bytes, cursor)?);
    cursor = checked_advance(bytes, cursor + 2, name_len)?;
    skip_payload_depth(bytes, cursor, tag_id, depth)
}

/// Skips an unnamed tag payload (the part after the name) for `tag_id`.
fn skip_payload_depth(
    bytes: &[u8],
    offset: usize,
    tag_id: u8,
    depth: usize,
) -> Result<usize, SubchunkParseError> {
    if depth > MAX_NBT_DEPTH {
        return Err(SubchunkParseError::PaletteMalformed { offset });
    }
    let cursor = match tag_id {
        TAG_BYTE => checked_advance(bytes, offset, 1)?,
        TAG_SHORT => checked_advance(bytes, offset, 2)?,
        TAG_INT | TAG_FLOAT => checked_advance(bytes, offset, 4)?,
        TAG_LONG | TAG_DOUBLE => checked_advance(bytes, offset, 8)?,
        TAG_BYTE_ARRAY => {
            let len = read_length(bytes, offset)?;
            checked_advance(bytes, offset + 4, len)?
        }
        TAG_STRING => {
            let len = usize::from(read_u16(bytes, offset)?);
            checked_advance(bytes, offset + 2, len)?
        }
        TAG_LIST => {
            let element = read_u8(bytes, offset)?;
            let len = read_length(bytes, offset + 1)?;
            let mut cursor = offset + 5;
            if element == TAG_END && len > 0 {
                return Err(SubchunkParseError::PaletteMalformed { offset });
            }
            for _ in 0..len {
                cursor = skip_payload_depth(bytes, cursor, element, depth + 1)?;
            }
            cursor
        }
        TAG_COMPOUND => {
            let mut cursor = offset;
            loop {
                let id = read_u8(bytes, cursor)?;
                if id == TAG_END {
                    break cursor + 1;
                }
                cursor = skip_named_payload_depth(bytes, cursor, depth + 1)?;
            }
        }
        TAG_INT_ARRAY => {
            let len = read_length(bytes, offset)?;
            checked_advance(bytes, offset + 4, len * 4)?
        }
        TAG_LONG_ARRAY => {
            let len = read_length(bytes, offset)?;
            checked_advance(bytes, offset + 4, len * 8)?
        }
        _ => return Err(SubchunkParseError::PaletteMalformed { offset }),
    };
    Ok(cursor)
}

fn checked_advance(bytes: &[u8], offset: usize, len: usize) -> Result<usize, SubchunkParseError> {
    let end = offset
        .checked_add(len)
        .filter(|&end| end <= bytes.len())
        .ok_or(SubchunkParseError::PaletteMalformed {
            offset: bytes.len(),
        })?;
    Ok(end)
}

fn read_u8(bytes: &[u8], offset: usize) -> Result<u8, SubchunkParseError> {
    bytes
        .get(offset)
        .copied()
        .ok_or(SubchunkParseError::PaletteMalformed { offset })
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, SubchunkParseError> {
    let raw = bytes
        .get(offset..offset + 2)
        .ok_or(SubchunkParseError::PaletteMalformed { offset })?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, SubchunkParseError> {
    let raw = bytes
        .get(offset..offset + 4)
        .ok_or(SubchunkParseError::PaletteMalformed { offset })?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn read_i32(bytes: &[u8], offset: usize) -> Result<i32, SubchunkParseError> {
    Ok(read_u32(bytes, offset)? as i32)
}

/// Reads an NBT length field, rejecting negative lengths.
fn read_length(bytes: &[u8], offset: usize) -> Result<usize, SubchunkParseError> {
    usize::try_from(read_i32(bytes, offset)?)
        .map_err(|_| SubchunkParseError::PaletteMalformed { offset })
}

/// Reads a ZigZag-encoded varint used by runtime-id palettes.
fn read_zigzag_varint(bytes: &[u8], offset: usize) -> Result<(usize, usize), SubchunkParseError> {
    let mut cursor = offset;
    let mut raw = 0_u64;
    let mut shift = 0_u32;
    loop {
        let byte = read_u8(bytes, cursor)?;
        cursor += 1;
        raw |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
        if shift >= 35 {
            return Err(SubchunkParseError::PaletteMalformed { offset: cursor });
        }
    }
    let signed = (raw >> 1) as i64 ^ -((raw & 1) as i64);
    let count =
        usize::try_from(signed).map_err(|_| SubchunkParseError::PaletteMalformed { offset })?;
    Ok((count, cursor))
}

/// Resolves the LevelDB directory from a world folder or a database folder.
fn resolve_db_dir(path: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let nested = path.join("db");
    if nested.is_dir() {
        return Ok(nested);
    }
    if path.join("CURRENT").is_file() {
        return Ok(path.to_path_buf());
    }
    Err(Box::new(io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "no Bedrock LevelDB found at {} or {}; pass the world folder that contains db/",
            nested.display(),
            path.display()
        ),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nbt_string(name: &str, value: &str) -> Vec<u8> {
        let mut out = vec![TAG_STRING];
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(value.len() as u16).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
        out
    }

    fn nbt_int(name: &str, value: i32) -> Vec<u8> {
        let mut out = vec![TAG_INT];
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        out
    }

    fn nbt_byte(name: &str, value: i8) -> Vec<u8> {
        let mut out = vec![TAG_BYTE];
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.push(value as u8);
        out
    }

    fn compound_open(name: &str) -> Vec<u8> {
        let mut out = vec![TAG_COMPOUND];
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out
    }

    /// One palette entry: an unnamed compound holding name, version, states.
    fn entry(name: &str, states: &[u8]) -> Vec<u8> {
        let mut out = compound_open("");
        out.extend(nbt_string("name", name));
        out.extend(nbt_int("version", 18_000_000));
        out.extend(compound_open("states"));
        out.extend_from_slice(states);
        out.push(TAG_END);
        out.push(TAG_END);
        out
    }

    fn layer(bits: u8, palette_type: u8, words: &[u8], entries: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![(bits << 1) | palette_type];
        out.extend_from_slice(words);
        if bits != 0 {
            if palette_type == 1 {
                let mut raw = (entries.len() as u64) << 1;
                loop {
                    let mut byte = (raw & 0x7f) as u8;
                    raw >>= 7;
                    if raw != 0 {
                        byte |= 0x80;
                    }
                    out.push(byte);
                    if raw == 0 {
                        break;
                    }
                }
            } else {
                out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            }
        }
        for entry in entries {
            out.extend_from_slice(entry);
        }
        out
    }

    /// Index words in which every block holds `index`.
    fn words_all(bits: u8, index: u16) -> Vec<u8> {
        let indices_per_word = 32 / usize::from(bits);
        let count = BLOCKS_PER_SUBCHUNK.div_ceil(indices_per_word);
        let mut out = Vec::with_capacity(count * 4);
        for word in 0..count {
            let mut value = 0_u32;
            for slot in 0..indices_per_word {
                if word * indices_per_word + slot < BLOCKS_PER_SUBCHUNK {
                    value |= u32::from(index) << (slot * usize::from(bits));
                }
            }
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn subchunk(version: u8, y: i8, layers: &[Vec<u8>]) -> Vec<u8> {
        let mut out = vec![version, layers.len() as u8];
        if version == 9 {
            out.push(y as u8);
        }
        for layer in layers {
            out.extend_from_slice(layer);
        }
        out
    }

    #[test]
    fn local_player_positions_use_little_endian_float_lists() {
        let mut bytes = vec![TAG_COMPOUND, 0, 0, TAG_LIST, 3, 0];
        bytes.extend(b"Pos");
        bytes.push(TAG_FLOAT);
        bytes.extend(3_i32.to_le_bytes());
        for value in [-123.25_f32, 75.5, 16.75] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.push(TAG_END);
        assert_eq!(parse_player_position(&bytes), Some([-123.25, 75.5, 16.75]));
        for len in 0..bytes.len() {
            assert_eq!(parse_player_position(&bytes[..len]), None);
        }
        let offset = 3 + 1 + 2 + 3 + 1 + 4;
        bytes[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(parse_player_position(&bytes), None);
    }

    #[test]
    fn level_dat_spawns_follow_the_eight_byte_header() {
        let mut bytes = vec![0; 8];
        bytes.extend([TAG_COMPOUND, 0, 0]);
        for (name, value) in [("SpawnX", -123_i32), ("SpawnY", 70), ("SpawnZ", 456)] {
            bytes.push(TAG_INT);
            bytes.extend((name.len() as u16).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes.push(TAG_END);
        assert_eq!(parse_level_spawn(&bytes), Some([-123.0, 70.0, 456.0]));
        assert_eq!(parse_level_spawn(&bytes[8..]), None);
        assert_eq!(parse_level_spawn(&bytes[..bytes.len() - 1]), None);
    }

    #[test]
    fn a_single_pass_world_matches_individual_column_reads() {
        use bedrock_leveldb::{WriteBatch, WriteOptions};
        let dir = std::env::temp_dir().join(format!(
            "spady-single-pass-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(dir.join("db")).unwrap();
        let mut expected = Vec::new();
        {
            let db = Db::open(
                dir.join("db"),
                OpenOptions {
                    create_if_missing: true,
                    ..OpenOptions::default()
                },
            )
            .unwrap();
            let mut batch = WriteBatch::new();
            for (x, z, y) in [(-1_i32, 2_i32, -4_i8), (-1, 2, 0), (3, -8, 1)] {
                let value = subchunk(9, y, &[layer(0, 0, &[], &[entry("minecraft:stone", &[])])]);
                let mut key = Vec::new();
                key.extend(x.to_le_bytes());
                key.extend(z.to_le_bytes());
                key.extend([SUBCHUNK_PREFIX, y as u8]);
                let palettes = decode_subchunk_palettes(&value).unwrap();
                expected.push(ChunkData {
                    x,
                    z,
                    index: y,
                    layers: palettes.layers,
                });
                batch.put(key, value);
            }
            // An empty record counts in stats, not in the materialized grids.
            let mut key = vec![0; 8];
            key.extend([SUBCHUNK_PREFIX, 0]);
            batch.put(key, vec![0]);
            batch.put(b"~local_player".to_vec(), vec![TAG_COMPOUND, 0, 0, TAG_END]);
            db.write(batch, WriteOptions::default()).unwrap();
            db.flush().unwrap();
        }
        {
            let reader = WorldReader::open(&dir).unwrap();
            assert_eq!(reader.spawn_position(), [0.0, 80.0, 0.0]);
            let mut world = load_world(&dir).unwrap();
            world.chunks.sort_by_key(|c| (c.x, c.z, c.index));
            expected.sort_by_key(|c| (c.x, c.z, c.index));
            assert_eq!(world.chunks, expected);
            assert_eq!(world.stats.subchunk_count, 4);
            assert_eq!(world.stats.decode_errors, 0);
            assert_eq!(world.stats.layers_total, 3);
            assert_eq!(world.stats.layers_parsed, 3);
            let mut columns = Vec::new();
            for (x, z) in [(-1, 2), (3, -8), (0, 0), (100, 100)] {
                let mut prefix = reader.read_column(x, z).unwrap().chunks;
                let mut gets = reader.read_column_point_gets(x, z).unwrap().chunks;
                prefix.sort_by_key(|c| c.index);
                gets.sort_by_key(|c| c.index);
                assert_eq!(prefix, gets);
                columns.extend(prefix);
            }
            columns.sort_by_key(|c| (c.x, c.z, c.index));
            assert_eq!(world.chunks, columns);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn uniform_layer_fills_the_whole_grid() {
        let bytes = subchunk(8, 0, &[layer(0, 0, &[], &[entry("minecraft:stone", &[])])]);
        let palettes = decode_subchunk_palettes(&bytes).unwrap();
        assert_eq!(palettes.layers.len(), 1);
        let layer = &palettes.layers[0];
        assert_eq!(layer.bits_per_index, 0);
        assert_eq!(layer.palette.len(), 1);
        assert_eq!(layer.block_grid.len(), BLOCKS_PER_SUBCHUNK);
        assert!(layer.block_grid.iter().all(|&id| id == 1));
    }

    #[test]
    fn unpacking_covers_every_bit_width() {
        for bits in VALID_BIT_WIDTHS {
            let palette_len = (1_usize << bits).clamp(2, BLOCK_IDS.len());
            let entries: Vec<Vec<u8>> = BLOCK_IDS[..palette_len]
                .iter()
                .map(|(name, _)| entry(name, &[]))
                .collect();
            let index = (palette_len - 1) as u16;
            let bytes = subchunk(8, 0, &[layer(bits, 0, &words_all(bits, index), &entries)]);

            let palettes = decode_subchunk_palettes(&bytes).unwrap();
            let layer = &palettes.layers[0];
            assert_eq!(layer.bits_per_index, bits);
            assert_eq!(layer.palette.len(), palette_len);
            let expected = BLOCK_IDS[index as usize].1;
            assert_eq!(layer.block_grid.len(), BLOCKS_PER_SUBCHUNK);
            assert!(
                layer.block_grid.iter().all(|&id| id == expected),
                "{bits}-bit layer unpacked wrong"
            );
        }
    }

    #[test]
    fn multi_layer_records_materialize_every_layer() {
        let bytes = subchunk(
            9,
            4,
            &[
                layer(
                    1,
                    0,
                    &words_all(1, 1),
                    &[entry("minecraft:air", &[]), entry("minecraft:stone", &[])],
                ),
                layer(
                    1,
                    0,
                    &words_all(1, 1),
                    &[entry("minecraft:air", &[]), entry("minecraft:water", &[])],
                ),
            ],
        );

        let palettes = decode_subchunk_palettes(&bytes).unwrap();
        assert_eq!(palettes.layers.len(), 2);
        assert_eq!(palettes.layers[0].palette[1].name, "minecraft:stone");
        assert_eq!(palettes.layers[1].palette[1].name, "minecraft:water");
        assert_eq!(palettes.layers[0].block_grid[0], 1);
        assert_eq!(palettes.layers[1].block_grid[0], 4);
    }

    #[test]
    fn unmapped_names_fall_back_to_the_sentinel() {
        let bytes = subchunk(
            8,
            0,
            &[layer(0, 0, &[], &[entry("minecraft:mystery_block", &[])])],
        );
        let palettes = decode_subchunk_palettes(&bytes).unwrap();
        assert!(palettes.layers[0]
            .block_grid
            .iter()
            .all(|&id| id == UNMAPPED_BLOCK_ID));
        assert_eq!(map_block_state_name("minecraft:stone"), 1);
    }

    #[test]
    fn block_state_properties_are_materialized() {
        let mut states = nbt_byte("snowy", 1);
        states.extend(nbt_int("age", -7));
        // A string property is skipped rather than hiding the rest of the state.
        states.extend(nbt_string("wall_block_type", "cobblestone"));
        let bytes = subchunk(
            8,
            0,
            &[layer(0, 0, &[], &[entry("minecraft:grass_block", &states)])],
        );

        let palettes = decode_subchunk_palettes(&bytes).unwrap();
        let state = &palettes.layers[0].palette[0];
        assert_eq!(state.name, "minecraft:grass_block");
        assert_eq!(state.version, 18_000_000);
        assert_eq!(
            state.states,
            vec![
                ("snowy".to_string(), StateValue::Byte(1)),
                ("age".to_string(), StateValue::Int(-7)),
            ]
        );
        assert_eq!(palettes.layers[0].block_grid[0], 3);
    }

    #[test]
    fn palette_index_past_the_palette_is_an_error() {
        let bytes = subchunk(
            8,
            0,
            &[layer(
                1,
                0,
                &words_all(1, 1),
                &[entry("minecraft:air", &[])],
            )],
        );
        assert_eq!(
            decode_subchunk_palettes(&bytes).unwrap_err(),
            SubchunkParseError::PaletteIndexOutOfRange {
                index: 1,
                palette_len: 1,
            }
        );
        // The header pass never reads the index array, so it still succeeds.
        assert!(decode_subchunk_header(&bytes).is_ok());
    }

    #[test]
    fn runtime_id_palettes_use_a_varint_count() {
        let bytes = subchunk(
            8,
            0,
            &[layer(
                2,
                1,
                &words_all(2, 0),
                &[entry("minecraft:air", &[]), entry("minecraft:dirt", &[])],
            )],
        );
        let palettes = decode_subchunk_palettes(&bytes).unwrap();
        assert_eq!(palettes.layers[0].palette_type, 1);
        assert_eq!(palettes.layers[0].palette.len(), 2);
        assert!(palettes.layers[0].block_grid.iter().all(|&id| id == 0));
    }

    #[test]
    fn subchunk_keys_begin_with_chunk_coordinates() {
        // A real key from a sampled world: chunk (47, 81), subchunk 0. Its first
        // byte is 0x2f only because x is 47, which is why a prefix scan on the
        // tag byte misses most records.
        let key = [0x2f, 0, 0, 0, 0x51, 0, 0, 0, SUBCHUNK_PREFIX, 0];
        assert_eq!(key.len(), SUBCHUNK_KEY_LEN);
        assert_eq!(subchunk_coords(&key), Some((47, 81, 0)));

        // Negative coordinates and a negative subchunk index round-trip.
        let mut negative = Vec::new();
        negative.extend_from_slice(&(-3_i32).to_le_bytes());
        negative.extend_from_slice(&(-7_i32).to_le_bytes());
        negative.push(SUBCHUNK_PREFIX);
        negative.push(0xf0);
        assert_eq!(subchunk_coords(&negative), Some((-3, -7, -16)));

        // A chunk key without a subchunk index, a plain player record, and a
        // dimension-tagged Nether subchunk are all not overworld subchunks.
        assert_eq!(subchunk_coords(&negative[..9]), None);
        assert_eq!(subchunk_coords(b"~local_player"), None);
        let mut nether = Vec::new();
        nether.extend_from_slice(&1_i32.to_le_bytes());
        nether.extend_from_slice(&1_i32.to_le_bytes());
        nether.extend_from_slice(&1_i32.to_le_bytes());
        nether.push(SUBCHUNK_PREFIX);
        nether.push(0);
        assert_eq!(subchunk_coords(&nether), None);
    }

    #[test]
    fn empty_marker_has_no_layers() {
        let palettes = decode_subchunk_palettes(&[EMPTY_MARKER_VERSION]).unwrap();
        assert!(palettes.layers.is_empty());

        let header = decode_subchunk_header(&[EMPTY_MARKER_VERSION]).unwrap();
        assert!(header.is_empty);
        assert_eq!(header.layer_count, 0);
    }
}
