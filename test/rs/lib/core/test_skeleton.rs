//! Skeletal hierarchy type contracts: topological ordering and cycle
//! rejection.

use oa::{
	Result,
	core::{Joint, Skeleton, SkeletonJoint, Transform},
	vlm::{Mat4, Vec3},
};

const fn v3(x: f32, y: f32, z: f32) -> Vec3 {
	Vec3 { x, y, z }
}

#[test]
fn skeleton_topological_sort_levels_and_cycle_rejection() -> Result<()> {
	// Intentionally supply joints out of topological order:
	// 0: hand (parent=2 forearm)
	// 1: root (parent=None)
	// 2: forearm (parent=3 upper_arm)
	// 3: upper_arm (parent=1 root)
	let make_joint = |name: &str, path: &str, parent: Option<u32>, y: f32| {
		let mut rest = Transform::new();
		rest.set_position(v3(0.0, y, 0.0));
		SkeletonJoint {
			name: name.to_string(),
			path: path.to_string(),
			parent,
			depth: 0,
			joint: Joint::new(),
			rest_transform: rest,
			bind_transform: Mat4::identity(),
			inverse_bind_matrix: Mat4::identity(),
			bone_length: y,
		}
	};

	let input = vec![
		make_joint("hand", "root/upper_arm/forearm/hand", Some(2), 0.5),
		make_joint("root", "root", None, 0.0),
		make_joint("forearm", "root/upper_arm/forearm", Some(3), 1.0),
		make_joint("upper_arm", "root/upper_arm", Some(1), 1.0),
	];

	let (skel, old_to_new) = Skeleton::new(1, "Arm", input)?;
	assert_eq!(skel.joint_count(), 4);
	assert_eq!(skel.bone_edges().len(), 3);
	assert_eq!(skel.level_offsets(), &[0, 1, 2, 3, 4]);

	// Verify strict parent < child invariant in sorted order.
	for (i, j) in skel.joints().iter().enumerate() {
		if let Some(p) = j.parent {
			assert!((p as usize) < i, "parent {p} must precede child {i}");
		}
	}
	assert_eq!(skel.joints()[old_to_new[1] as usize].name, "root");
	assert_eq!(skel.joints()[old_to_new[0] as usize].name, "hand");
	assert_eq!(skel.find_joint("forearm"), Some(old_to_new[2]));
	assert_eq!(
		skel.find_joint("root/upper_arm/forearm/hand"),
		Some(old_to_new[0])
	);

	// Cycle rejection: A -> B -> A
	let cyclic = vec![
		make_joint("a", "a", Some(1), 1.0),
		make_joint("b", "b", Some(0), 1.0),
	];
	assert!(Skeleton::new(2, "Cyclic", cyclic).is_err());

	// Empty skeleton rejection
	assert!(Skeleton::new(3, "Empty", Vec::new()).is_err());
	Ok(())
}
