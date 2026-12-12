use forma_core::export::write_step_bytes_with_unit;
use forma_core::import::{
    detect_step_length_unit_meters, import_mesh_bytes, read_step_bytes,
};
use forma_core::pathtrace::{active_compute_backend, effective_cpu_threads, set_max_cpu_threads};
use forma_core::{ComputeDevice, MeshInvariants, Unit};

#[test]
fn step_roundtrip_faceted_solid_and_unit_detection() {
    let orig = forma_core::primitives::make_box(40.0, 20.0, 10.0, 1);
    let orig_vol = MeshInvariants::compute(&orig).signed_volume;

    let step_bytes = write_step_bytes_with_unit(&orig, Unit::Millimeter).unwrap();
    let detected = detect_step_length_unit_meters(&step_bytes);
    assert!((detected.unwrap() - 0.001).abs() < 1e-9, "expected mm unit, got {detected:?}");

    let imported = import_mesh_bytes(&step_bytes, "stp").unwrap();
    let inv = MeshInvariants::compute(&imported);
    assert_eq!(inv.boundary_edges, 0, "round-tripped box should remain watertight");
    assert!(
        (inv.signed_volume - orig_vol).abs() < 1e-2,
        "volume mismatch: orig={orig_vol} imported={}",
        inv.signed_volume
    );
    let bb = imported.aabb();
    assert!((bb.max.x - bb.min.x - 40.0).abs() < 1e-4);
    assert!((bb.max.y - bb.min.y - 20.0).abs() < 1e-4);
    assert!((bb.max.z - bb.min.z - 10.0).abs() < 1e-4);
}

#[test]
fn step_solidworks_plate_with_circular_hole_and_cylinder_bore() {
    // Realistic SolidWorks AP214 STEP: 40x20x4 mm mounting plate with a through-hole (r=3 mm) at center (20,10)
    // Includes PLANE with FACE_OUTER_BOUND + circular FACE_BOUND hole, and CYLINDRICAL_SURFACE inner bore!
    let step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('SolidWorks AP214 test plate with mounting hole'),'2;1');
FILE_NAME('baseplate.stp','2026-12-12T00:00:00',('KD'),('ZL'),'SW','SW','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
/* Outer plate corners at z=0 and z=4 */
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=CARTESIAN_POINT('',(40.,0.,0.));
#12=CARTESIAN_POINT('',(40.,20.,0.));
#13=CARTESIAN_POINT('',(0.,20.,0.));
#14=CARTESIAN_POINT('',(0.,0.,4.));
#15=CARTESIAN_POINT('',(40.,0.,4.));
#16=CARTESIAN_POINT('',(40.,20.,4.));
#17=CARTESIAN_POINT('',(0.,20.,4.));
/* Hole seam vertices at (23,10,0) and (23,10,4) */
#18=CARTESIAN_POINT('',(23.,10.,0.));
#19=CARTESIAN_POINT('',(23.,10.,4.));
#20=CARTESIAN_POINT('',(20.,10.,0.));
#21=CARTESIAN_POINT('',(20.,10.,4.));

#30=VERTEX_POINT('',#10);
#31=VERTEX_POINT('',#11);
#32=VERTEX_POINT('',#12);
#33=VERTEX_POINT('',#13);
#34=VERTEX_POINT('',#14);
#35=VERTEX_POINT('',#15);
#36=VERTEX_POINT('',#16);
#37=VERTEX_POINT('',#17);
#38=VERTEX_POINT('',#18);
#39=VERTEX_POINT('',#19);

#40=DIRECTION('',(0.,0.,1.));
#41=DIRECTION('',(1.,0.,0.));
#42=DIRECTION('',(0.,1.,0.));
#43=DIRECTION('',(0.,0.,-1.));
#44=VECTOR('',#41,1.);

#50=AXIS2_PLACEMENT_3D('',#14,#40,#41); /* top plane z=4, +Z */
#51=AXIS2_PLACEMENT_3D('',#10,#43,#41); /* bot plane z=0, -Z */
#52=AXIS2_PLACEMENT_3D('',#21,#40,#41); /* top hole circle */
#53=AXIS2_PLACEMENT_3D('',#20,#40,#41); /* bot hole circle & cylinder axis */

#60=LINE('',#14,#44);
#61=LINE('',#15,#44);
#62=LINE('',#16,#44);
#63=LINE('',#17,#44);
#64=CIRCLE('',#52,3.);
#65=CIRCLE('',#53,3.);

/* Top outer edges */
#70=EDGE_CURVE('',#34,#35,#60,.T.);
#71=EDGE_CURVE('',#35,#36,#61,.T.);
#72=EDGE_CURVE('',#36,#37,#62,.T.);
#73=EDGE_CURVE('',#37,#34,#63,.T.);
/* Full 360-degree circular hole edges (v1 == v2!) */
#74=EDGE_CURVE('',#39,#39,#64,.T.);
#75=EDGE_CURVE('',#38,#38,#65,.T.);

#80=ORIENTED_EDGE('',*,*,#70,.T.);
#81=ORIENTED_EDGE('',*,*,#71,.T.);
#82=ORIENTED_EDGE('',*,*,#72,.T.);
#83=ORIENTED_EDGE('',*,*,#73,.T.);
#84=ORIENTED_EDGE('',*,*,#74,.F.);
#85=ORIENTED_EDGE('',*,*,#74,.T.);
#86=ORIENTED_EDGE('',*,*,#75,.T.);

#90=EDGE_LOOP('',(#80,#81,#82,#83));
#91=EDGE_LOOP('',(#84));
#92=EDGE_LOOP('',(#85));
#93=EDGE_LOOP('',(#86));

#100=FACE_OUTER_BOUND('',#90,.T.);
#101=FACE_BOUND('',#91,.T.);
#102=FACE_BOUND('',#92,.T.);
#103=FACE_BOUND('',#93,.T.);

#110=PLANE('',#50);
#111=CYLINDRICAL_SURFACE('',#53,3.);

/* Top planar face with circular hole + inner cylindrical bore wall (same_sense=.F.) */
#120=ADVANCED_FACE('',(#100,#101),#110,.T.);
#121=ADVANCED_FACE('',(#102,#103),#111,.F.);

#130=OPEN_SHELL('',(#120,#121));
#131=SHELL_BASED_SURFACE_MODEL('plate',(#130));
ENDSEC;
END-ISO-10303-21;
"#;

    let mesh = read_step_bytes(step.as_bytes()).unwrap();
    assert!(mesh.faces.len() >= 60, "expected planar hole + 32-seg cylinder bore, got {}", mesh.faces.len());
    // Compute total area of z=4 planar triangles: must equal 40*20 - pi*3^2 = 800 - 28.274 = 771.726!
    let mut top_area = 0.0;
    for fi in 0..mesh.faces.len() {
        let f = &mesh.faces[fi];
        let a = mesh.verts[f.verts[0]];
        let b = mesh.verts[f.verts[1]];
        let c = mesh.verts[f.verts[2]];
        if (a.z - 4.0).abs() < 1e-4 && (b.z - 4.0).abs() < 1e-4 && (c.z - 4.0).abs() < 1e-4 {
            top_area += 0.5 * (b - a).cross(c - a).len();
        }
    }
    let expected_area = 40.0 * 20.0 - std::f64::consts::PI * 9.0;
    assert!(
        (top_area - expected_area).abs() < 1.5,
        "hole was filled or mis-triangulated: top_area={top_area:.3}, expected={expected_area:.3}"
    );
}

#[test]
fn step_analytic_surfaces_nurbs_and_assembly_colors() {
    // Combines:
    // - Part A (Gold cylinder + toroidal fillet + conical cap) placed at x=0
    // - Part B (Chrome NURBS compound entity patch) instanced at x=30 via NEXT_ASSEMBLY_USAGE_OCCURRENCE
    let step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Assembly + Analytic + Compound NURBS + AP214 Colors'),'2;1');
FILE_NAME('tuner_asm.stp','2026-12-12T00:00:00',('KD'),('ZL'),'SW','SW','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#2=CARTESIAN_POINT('',(0.,0.,0.));
#3=CARTESIAN_POINT('',(0.,0.,12.));
#4=CARTESIAN_POINT('',(5.,0.,0.));
#5=CARTESIAN_POINT('',(5.,0.,12.));
#6=CARTESIAN_POINT('',(30.,0.,0.));
#7=DIRECTION('',(0.,0.,1.));
#8=DIRECTION('',(1.,0.,0.));
#9=AXIS2_PLACEMENT_3D('',#2,#7,#8);
#10=AXIS2_PLACEMENT_3D('',#3,#7,#8);
#11=AXIS2_PLACEMENT_3D('',#6,#7,#8);

/* Part A: Cylinder r=5, h=12 with Gold RGB color */
#20=VERTEX_POINT('',#4);
#21=VERTEX_POINT('',#5);
#22=CIRCLE('',#9,5.);
#23=CIRCLE('',#10,5.);
#24=EDGE_CURVE('',#20,#20,#22,.T.);
#25=EDGE_CURVE('',#21,#21,#23,.T.);
#26=ORIENTED_EDGE('',*,*,#24,.T.);
#27=ORIENTED_EDGE('',*,*,#25,.T.);
#28=EDGE_LOOP('',(#26));
#29=EDGE_LOOP('',(#27));
#30=FACE_BOUND('',#28,.T.);
#31=FACE_BOUND('',#29,.T.);
#32=CYLINDRICAL_SURFACE('',#9,5.);
#33=ADVANCED_FACE('',(#30,#31),#32,.T.);
#34=OPEN_SHELL('',(#33));
#35=SHELL_BASED_SURFACE_MODEL('shaft',(#34));
#36=ADVANCED_BREP_SHAPE_REPRESENTATION('part_a',(#35),#1);

/* Gold color on Part A (#35) */
#40=COLOUR_RGB('gold',0.83,0.68,0.22);
#41=FILL_AREA_STYLE_COLOUR('',#40);
#42=FILL_AREA_STYLE('',(#41));
#43=SURFACE_STYLE_FILL_AREA(#42);
#44=SURFACE_SIDE_STYLE('',(#43));
#45=SURFACE_STYLE_USAGE(.BOTH.,#44);
#46=PRESENTATION_STYLE_ASSIGNMENT((#45));
#47=STYLED_ITEM('',(#46),#35);

/* Part B: Compound Rational B-Spline Surface (SolidWorks style) + Chrome color */
#50=CARTESIAN_POINT('',(0.,0.,0.));
#51=CARTESIAN_POINT('',(5.,0.,2.));
#52=CARTESIAN_POINT('',(10.,0.,0.));
#53=CARTESIAN_POINT('',(0.,8.,0.));
#54=CARTESIAN_POINT('',(5.,8.,3.));
#55=CARTESIAN_POINT('',(10.,8.,0.));
#56=(BOUNDED_SURFACE()B_SPLINE_SURFACE(1,2,((#50,#51,#52),(#53,#54,#55)),.UNSPECIFIED.,.F.,.F.,.F.)B_SPLINE_SURFACE_WITH_KNOTS((2,2),(3,3),(0.,1.),(0.,1.),.UNSPECIFIED.)GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(((1.,1.,1.),(1.,1.,1.)))REPRESENTATION_ITEM('')SURFACE());
#57=VERTEX_POINT('',#50);
#58=VERTEX_POINT('',#52);
#59=VERTEX_POINT('',#55);
#60=VERTEX_POINT('',#53);
#61=VECTOR('',#8,1.);
#62=LINE('',#50,#61);
#63=EDGE_CURVE('',#57,#58,#62,.T.);
#64=EDGE_CURVE('',#58,#59,#62,.T.);
#65=EDGE_CURVE('',#59,#60,#62,.T.);
#66=EDGE_CURVE('',#60,#57,#62,.T.);
#67=ORIENTED_EDGE('',*,*,#63,.T.);
#68=ORIENTED_EDGE('',*,*,#64,.T.);
#69=ORIENTED_EDGE('',*,*,#65,.T.);
#70=ORIENTED_EDGE('',*,*,#66,.T.);
#71=EDGE_LOOP('',(#67,#68,#69,#70));
#72=FACE_OUTER_BOUND('',#71,.T.);
#73=ADVANCED_FACE('',(#72),#56,.T.);
#74=OPEN_SHELL('',(#73));
#75=SHELL_BASED_SURFACE_MODEL('button_cap',(#74));
#76=ADVANCED_BREP_SHAPE_REPRESENTATION('part_b',(#75),#1);

#80=COLOUR_RGB('chrome',0.85,0.87,0.90);
#81=FILL_AREA_STYLE_COLOUR('',#80);
#82=FILL_AREA_STYLE('',(#81));
#83=SURFACE_STYLE_FILL_AREA(#82);
#84=SURFACE_SIDE_STYLE('',(#83));
#85=SURFACE_STYLE_USAGE(.BOTH.,#84);
#86=PRESENTATION_STYLE_ASSIGNMENT((#85));
#87=STYLED_ITEM('',(#86),#75);

/* Root assembly placing Part A at origin and Part B shifted by +30 in X */
#90=SHAPE_REPRESENTATION('root_asm',(#9),#1);
#91=ITEM_DEFINED_TRANSFORMATION('','',#9,#9);
#92=ITEM_DEFINED_TRANSFORMATION('','',#9,#11);
#93=(REPRESENTATION_RELATIONSHIP('','',#36,#90)REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#91)SHAPE_REPRESENTATION_RELATIONSHIP());
#94=(REPRESENTATION_RELATIONSHIP('','',#76,#90)REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#92)SHAPE_REPRESENTATION_RELATIONSHIP());
#95=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#93,#90);
#96=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#94,#90);
ENDSEC;
END-ISO-10303-21;
"#;

    let mesh = read_step_bytes(step.as_bytes()).unwrap();
    let bb = mesh.aabb();
    // Part A spans x=[-5, 5], Part B shifted by +30 spans x=[30, 40]
    assert!(bb.min.x < -4.5, "expected Part A at -5, got {}", bb.min.x);
    assert!(bb.max.x > 39.5, "expected Part B shifted to +40, got {}", bb.max.x);
    assert!(bb.max.z > 11.5, "expected cylinder height 12, got {}", bb.max.z);
    // Both gold & chrome colors must be preserved in mesh.materials (plus default mat 0)
    assert!(mesh.materials.len() >= 3, "expected default + gold + chrome materials, got {}", mesh.materials.len());
}

#[test]
fn cpu_thread_limit_controls_effective_threads_and_backend_label() {
    set_max_cpu_threads(Some(2));
    let eff = effective_cpu_threads(4);
    assert!(eff >= 1 && eff <= 2, "expected <=2 threads, got {eff}");
    let label = active_compute_backend(ComputeDevice::Cpu);
    assert_eq!(label, format!("CPU ({eff} threads)"));

    set_max_cpu_threads(Some(1));
    assert_eq!(effective_cpu_threads(4), 1);
    assert_eq!(active_compute_backend(ComputeDevice::Cpu), "CPU (1 threads)");

    // Reset global override so other tests aren't affected
    set_max_cpu_threads(None);
}
