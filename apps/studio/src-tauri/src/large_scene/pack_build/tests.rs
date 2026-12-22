use super::*;

#[test]
fn f7_f8_multiple_tiles_conserve_points_and_bad_leaf_keeps_valid_parent() {
    let stage = StageDir::create(&std::env::temp_dir()).unwrap();
    let pages = stage.path().join("pages");
    fs::create_dir(&pages).unwrap();
    let fields: Vec<_> = [
        "x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        "opacity", "f_dc_0", "f_dc_1", "f_dc_2",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, name)| (name.to_string(), i))
    .collect();
    let reusable_pages = BTreeMap::new();
    let mut tree = BuildTree {
        folder: stage.path(),
        names: &fields,
        reusable_pages: &reusable_pages,
        nodes: Vec::new(),
    };
    let points_per_tile = MAX_PAGE_POINTS as usize + 17;
    let mut roots = Vec::new();
    for tile in 0..16 {
        let path = stage.path().join(tile.to_string());
        let mut file = BufWriter::new(File::create(&path).unwrap());
        for i in 0..points_per_tile {
            let point = [
                (tile % 4) as f32 + i as f32 * 0.0001,
                (tile / 4) as f32,
                0.0,
                -6.0,
                -6.0,
                -6.0,
                1.0,
                0.0,
                0.0,
                0.0,
                3.0,
                0.5,
                0.5,
                0.5,
            ];
            for value in point {
                file.write_all(&value.to_le_bytes()).unwrap();
            }
        }
        file.flush().unwrap();
        drop(file);
        roots.push(build_tile(&mut tree, &path, points_per_tile, &|| Ok(())).unwrap());
    }
    let root = tree.combine(roots).unwrap().id;
    tree.set_levels(root);
    let mut manifest = ScenePack {
        schema_version: 1,
        asset_type: "large-scene-pack".into(),
        fusion_revision: "a".repeat(64),
        fusion_hash: "b".repeat(64),
        sh_degree: 0,
        root,
        finest_point_count: (16 * points_per_tile).to_string(),
        nodes: tree.nodes,
    };
    manifest.validate().unwrap();
    assert_eq!(
        manifest
            .nodes
            .iter()
            .filter(|node| node.children.is_empty())
            .count(),
        32
    );
    assert!(manifest.nodes[root as usize].page.point_count <= PROXY_POINTS as u32);
    let leaf = &manifest.nodes[0].page;
    fs::write(stage.path().join(&leaf.relative_path), b"truncated").unwrap();
    assert!(leaf.read(stage.path()).is_err());
    assert!(manifest.nodes[root as usize]
        .page
        .read(stage.path())
        .is_ok());
    let original = manifest.nodes[0].page.clone();
    manifest.nodes[0].page.relative_path = "../manifest.json".into();
    assert!(manifest.validate().is_err());
    manifest.nodes[0].page = original;
    manifest.nodes[root as usize].children = vec![root];
    assert!(manifest.validate().is_err());
}
