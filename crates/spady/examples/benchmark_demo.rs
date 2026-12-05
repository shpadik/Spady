//! Native UI smoke-test with generated terrain, never a player's world.
//! `cargo run -p spady --example benchmark_demo`
//! Click FPS TEST, wait for the real 2+5+30 second protocol, inspect/copy
//! the result, then close the window. Software-driver results are not phone FPS.
use bedrock_leveldb::{Db, OpenOptions, WriteBatch, WriteOptions};

fn entry(name: &str, out: &mut Vec<u8>) {
    out.extend([10, 0, 0, 8, 4, 0]);
    out.extend(b"name");
    out.extend((name.len() as u16).to_le_bytes());
    out.extend(name.as_bytes());
    out.push(0);
}

fn main() {
    spady::init_logging();
    let path = std::env::temp_dir().join(format!("spady-benchmark-demo-{}", std::process::id()));
    std::fs::create_dir_all(path.join("db")).unwrap();
    {
        let db = Db::open(
            path.join("db"),
            OpenOptions {
                create_if_missing: true,
                ..OpenOptions::default()
            },
        )
        .unwrap();
        let mut batch = WriteBatch::new();
        for x in -13_i32..=13 {
            for z in -13_i32..=13 {
                for section in 0_i8..=4 {
                    let mut value = vec![9, 1, section as u8, 2];
                    let mut words = [0_u32; 128];
                    for lx in 0..16 {
                        for lz in 0..16 {
                            let height = 53
                                + (((x * 16 + lx) as f32 * 0.043).sin() * 7.0
                                    + ((z * 16 + lz) as f32 * 0.051).cos() * 5.0)
                                    as i32;
                            for ly in 0..16 {
                                if i32::from(section) * 16 + ly <= height {
                                    let index = (lx * 256 + lz * 16 + ly) as usize;
                                    words[index / 32] |= 1 << (index % 32);
                                }
                            }
                        }
                    }
                    for word in words {
                        value.extend(word.to_le_bytes());
                    }
                    value.extend(2_i32.to_le_bytes());
                    entry("minecraft:air", &mut value);
                    entry("minecraft:stone", &mut value);
                    let mut key = x.to_le_bytes().to_vec();
                    key.extend(z.to_le_bytes());
                    key.extend([0x2f, section as u8]);
                    batch.put(key, value);
                }
            }
        }
        db.write(batch, WriteOptions::default()).unwrap();
        db.flush().unwrap();
    }
    log::info!("Generated benchmark demo: {}", path.display());
    let world = spady::spawn_load(vec![path.clone()]);
    spady::run(world, winit::event_loop::EventLoop::new().unwrap()).unwrap();
    std::fs::remove_dir_all(path).unwrap();
}
