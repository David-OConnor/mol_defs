//! For setting up and rendering nucleic acids: DNA and RNA. DNA uses a connected
//! canonical B-form repeat with Amber topology and hydrogen geometry. RNA uses
//! rigid-template placement.
//!
//! Ref pic: https://upload.wikimedia.org/wikipedia/commons/4/4c/DNA_Structure%2BKey%2BLabelled.pn_NoBB.png
//!
//! # DNA construction
//!
//! `MoleculeNucleicAcid::from_seq` constructs an all-atom DNA strand or antiparallel
//! duplex from a sequence supplied in 5′→3′ order. DNA construction is implemented
//! in `dna.rs`.
//!
//! Heavy-atom positions use the Arnott B-DNA fiber-diffraction model, with a rise of
//! 3.38 Å and a twist of 36° per base pair. `b_dna_coordinates.rs` contains the
//! coordinate table and its source attribution. The coordinates, rise and twist
//! jointly determine backbone geometry; changing the helical parameters requires
//! refitting the backbone to preserve bond lengths and angles.
//!
//! Amber OL24 templates supply atom names, connectivity, force-field types, charges
//! and hydrogen geometry. Hydrogens are placed in local frames defined by bonded
//! heavy atoms. Each strand has 5′ and 3′ hydroxyl termini. A single nucleotide uses
//! the corresponding neutral template (`DAN`, `DTN`, `DCN` or `DGN`).
//!
//! Residues are stored in 5′→3′ order, with one residue per nucleotide. In a duplex,
//! the input strand is followed by its reverse complement. Atoms carry chain indices
//! 0 and 1, and covalent bonds connect adjacent residues within each strand.
//! Single-stranded output has the same coordinates as the first strand of the
//! corresponding duplex. The helix axis is along Y.
//!
//! The result is an idealized B-form starting structure. It does not model
//! sequence-dependent equilibrium geometry or the conformational ensemble of free
//! single-stranded DNA. Construction is deterministic and performs no energy
//! minimization or molecular dynamics.
//!
//! Run `cargo test --lib nucleic_acid` to check geometry and topology.

use std::{collections::HashMap, f64::consts::TAU, fmt::Display, io};

mod b_dna_coordinates;
mod dna;

use bincode::{Decode, Encode};
use bio_files::{
    BondType, ResidueEnd, ResidueType,
    mol_templates::{TemplateData, load_templates},
};
use dynamics::params::amber::{OL24_LIB, RNA_LIB};
use lin_alg::f64::{Quaternion, Vec3, Y_VEC};
use na_seq::{
    AminoAcid,
    Element::Hydrogen,
    Nucleotide::{self, *},
};

use crate::{
    molecules::{
        Atom, Bond, MolGeneric, MolGenericRef, MolType, Residue, common::MoleculeCommon,
        peptide::MoleculePeptide,
    },
    util::rotate_atoms_about_point,
};

// Axial rise; height difference between two consecutive bases.
// This is a suitable default for B-DNA. (Note: Measurement of 3.17 from bdna mmCIF file, with radius of 4.65)
const RISE: f64 = 3.4;

// ~10.5 bp per turn, so ~34 Å per helical turn (10.5 × 3.4)
const TWIST: f64 = 34.0_f64.to_radians();

// Used for aligning bases with each other. These are distances between the heavy atoms; not the H.
// These are all div2. First listed name is for first listed NT. I.e. A: N1 to T: N3.
const H_BOND_AT_N1_N3_DIV2: f64 = 2.85 / 2.;
// todo: Update these A/R
const H_BOND_CG_N3_N1_DIV2: f64 = 2.83 / 2.;

#[derive(Debug, Clone, Copy, PartialEq, Default, Encode, Decode)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NucleicAcidType {
    #[default]
    Dna,
    Rna,
}

impl Display for NucleicAcidType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = match self {
            Self::Dna => "DNA",
            Self::Rna => "RNA",
        };
        write!(f, "{v}")?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Encode, Decode)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Strands {
    Single,
    #[default]
    Double,
}

impl Display for Strands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = match self {
            Self::Single => "Single",
            Self::Double => "Double",
        };
        write!(f, "{v}")?;
        Ok(())
    }
}

/// Returns an arbitrary nucleotide combination that codes for the AA in question.
fn _nts_from_aa(aa: AminoAcid) -> Option<[Nucleotide; 3]> {
    use AminoAcid::*;
    Some(match aa {
        Cit => return None,
        Arg => [A, G, G],
        His => [C, A, C],
        Lys => [A, A, G],
        Asp => [G, A, C],
        Glu => [G, A, G],
        Ser => [T, C, A],
        Thr => [A, C, A],
        Asn => [A, A, C],
        Gln => [C, A, G],
        Cys => [T, G, C],
        Sec => [A, A, A], // todo temp. Find it.,
        Gly => [G, G, A],
        Pro => [C, C, A],
        Ala => [G, C, A],
        Val => [G, T, A],
        Ile => [A, T, A],
        Leu => [C, T, A],
        Met => [A, T, G],
        Phe => [T, T, C],
        Tyr => [T, A, C],
        Trp => [T, G, G],
    })
}

/// Represents a nucleic acid as a collection of atoms and bonds. Omits mol-generic fields.
#[derive(Debug, Default, Clone)]
pub struct MoleculeNucleicAcid {
    pub na_type: NucleicAcidType,
    pub common: MoleculeCommon,
    pub residues: Vec<Residue>,
    pub seq: Vec<Nucleotide>,
    // pub bonds_hydrogen: Vec<HydrogenBond>,
    /// This is in the same vein as used by nucleic acid sequencing tools
    /// for example, things like promoters, operators, RNA bind site, etc.
    /// todo: Use the same struct as PlasCAD, or similar?
    pub features: Vec<(String, (usize, usize))>,
}

fn atom_pos_from_name(atoms: &[Atom], name: &str) -> Vec3 {
    for atom in atoms {
        if atom.type_in_res_general.as_deref() == Some(name) {
            return atom.posit;
        }
    }
    panic!("Atom of name {} not found", name);
}

/// We use this for finding our pivot to align to the helix centroid (ish),
/// and rotate around for the twist. We pick the atom closest to the rotation
/// point, then offset it slightly.
fn base_center_ref(atoms_base: &[Atom], nt: Nucleotide) -> Vec3 {
    let (name_heavy, name_dir_ref, offset) = match nt {
        A => ("N1", "C4", -H_BOND_AT_N1_N3_DIV2), // The atom across the ring.
        T => ("N3", "H3", H_BOND_AT_N1_N3_DIV2),
        C => ("N3", "C6", -H_BOND_CG_N3_N1_DIV2), // The atom across the ring.
        G => ("N1", "H1", H_BOND_CG_N3_N1_DIV2),
    };
    let heavy = atom_pos_from_name(atoms_base, name_heavy);
    let dir_ref = atom_pos_from_name(atoms_base, name_dir_ref);

    let dir = (dir_ref - heavy).to_normalized();
    heavy + dir * offset
}

/// Find the normal vector to the plane of the base atoms.
fn find_base_plane_norm(template: &TemplateData) -> Vec3 {
    // These are arbitrary base atom labels shared by all NTs.
    let n1 = template.find_atom_by_name("N1").unwrap();
    let c2 = template.find_atom_by_name("C2").unwrap();
    let c3 = template.find_atom_by_name("C4").unwrap();

    let v1 = n1.posit - c2.posit;
    let v2 = c3.posit - c2.posit;
    v1.cross(v2).to_normalized()
}

/// Align the complementary nucleotide using the base pair's hydrogen bonds.
fn align_bases(
    template: &TemplateData,
    nt: Nucleotide,
    atoms_base: &[Atom],
    atoms_comp: &mut [Atom],
    helix_angle: f64,
) {
    let plane_aligner = Quaternion::from_unit_vecs(find_base_plane_norm(template), -Y_VEC);
    let anchor = template.find_atom_by_name("N1").unwrap().posit;
    rotate_atoms_about_point(atoms_comp, anchor, plane_aligner);

    let center = base_center_ref(atoms_base, nt);
    let offset = center - base_center_ref(atoms_comp, nt.complement());
    for atom in atoms_comp.iter_mut() {
        atom.posit += offset;
    }

    let angle = match nt {
        A | G => 25.,
        T | C => -25.,
    } * TAU
        / 32.
        + helix_angle;
    rotate_atoms_about_point(
        atoms_comp,
        center,
        Quaternion::from_axis_angle(Y_VEC, angle),
    );
}

fn build_rna(
    seq: &[Nucleotide],
    templates: &HashMap<String, TemplateData>,
    strands: Strands,
) -> io::Result<(Vec<Atom>, Vec<Bond>, Vec<Residue>)> {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    let mut residues = Vec::new();
    let mut complements = Vec::new();

    let load = |nt: Nucleotide, i| -> io::Result<_> {
        let letter = if nt == T {
            "U".to_owned()
        } else {
            nt.to_str_upper()
        };
        let suffix = match i {
            _ if seq.len() == 1 => "N",
            0 => "5",
            _ if i + 1 == seq.len() => "3",
            _ => "",
        };

        let key = format!("{letter}{suffix}");
        let template = templates
            .get(&key)
            .ok_or_else(|| io::Error::other(format!("Unable to find RNA template {key}")))?;
        let atoms: Vec<_> = template.atoms.iter().map(Atom::from).collect();

        Ok((letter, template, atoms))
    };

    let mut append = |letter: String,
                      template: &TemplateData,
                      mut nucleotide: Vec<Atom>,
                      chain,
                      i,
                      previous_o3: &mut Option<usize>|
     -> io::Result<()> {
        let start = atoms.len();
        let residue = residues.len();
        let mut indices = HashMap::with_capacity(nucleotide.len());
        for (i, atom) in nucleotide.iter_mut().enumerate() {
            indices.insert(atom.serial_number, start + i);
            atom.serial_number = (start + i) as u32 + 1;
            atom.residue = Some(residue);
            atom.chain = Some(chain);
        }
        atoms.extend(nucleotide);

        let mut add_bond = |a: usize, b: usize, kind| {
            let mut bond = Bond::new_basic(atoms[a].serial_number, atoms[b].serial_number, kind);
            bond.atom_0 = a;
            bond.atom_1 = b;
            bonds.push(bond);
        };
        for bond in &template.bonds {
            add_bond(
                indices[&bond.atom_0_sn],
                indices[&bond.atom_1_sn],
                bond.bond_type,
            );
        }

        let index = |name| {
            template
                .find_atom_by_name(name)
                .map(|a| indices[&a.serial_number])
                .ok_or_else(|| io::Error::other(format!("Missing RNA atom {name}")))
        };
        if let Some(o3) = *previous_o3 {
            add_bond(o3, index("P")?, BondType::Single);
        }
        *previous_o3 = Some(index("O3'")?);

        let end = if i == 0 {
            ResidueEnd::NTerminus
        } else if i + 1 == seq.len() {
            ResidueEnd::CTerminus
        } else {
            ResidueEnd::Internal
        };
        residues.push(Residue {
            serial_number: residue as u32 + 1,
            res_type: ResidueType::Other(letter),
            atom_sns: atoms[start..].iter().map(|a| a.serial_number).collect(),
            atoms: (start..atoms.len()).collect(),
            dihedral: None,
            end,
            active_site: false,
        });

        Ok(())
    };

    let mut previous_o3 = None;
    for (i, &nt) in seq.iter().enumerate() {
        let (letter, template, mut nucleotide) = load(nt, i)?;
        let align = Quaternion::from_unit_vecs(find_base_plane_norm(template), Y_VEC);
        let anchor = template.find_atom_by_name("N1").unwrap().posit;
        rotate_atoms_about_point(&mut nucleotide, anchor, align);

        let pivot = Vec3::new(0., RISE * i as f64, 0.);
        let offset = pivot - base_center_ref(&nucleotide, nt);
        for atom in &mut nucleotide {
            atom.posit += offset;
        }

        let mut angle = TWIST * i as f64;
        if matches!(nt, T | C) {
            angle += 10. * TAU / 16.;
        }
        rotate_atoms_about_point(
            &mut nucleotide,
            pivot,
            Quaternion::from_axis_angle(Y_VEC, angle),
        );

        if strands == Strands::Double {
            let (name, template, mut complement) = load(nt.complement(), seq.len() - 1 - i)?;
            align_bases(template, nt, &nucleotide, &mut complement, angle);
            complements.push((name, template, complement));
        }

        append(letter, template, nucleotide, 0, i, &mut previous_o3)?;
    }

    previous_o3 = None;
    for (i, (letter, template, nucleotide)) in complements.into_iter().rev().enumerate() {
        append(letter, template, nucleotide, 1, i, &mut previous_o3)?;
    }

    Ok((atoms, bonds, residues))
}

impl MoleculeNucleicAcid {
    /// Build an all-atom, hydroxyl-terminated DNA strand or antiparallel duplex.
    /// DNA uses canonical Arnott B-form geometry (3.38 Å rise, 36° twist).
    /// The input is 5′→3′; duplex residues contain that strand followed by its
    /// reverse complement, also in 5′→3′ order. A single strand has exactly the
    /// same coordinates as the first strand of the duplex.
    /// This is an idealized starting structure, not an equilibrated conformation.
    /// RNA uses rigid-template placement on both strands.
    pub fn from_seq(
        seq: &[Nucleotide],
        na_type: NucleicAcidType,
        strands: Strands,
        templates_dna: &HashMap<String, TemplateData>,
        templates_rna: &HashMap<String, TemplateData>,
    ) -> io::Result<Self> {
        let templates = match na_type {
            NucleicAcidType::Dna => templates_dna,
            NucleicAcidType::Rna => templates_rna,
        };

        let (atoms, bonds, residues) = match na_type {
            NucleicAcidType::Dna => dna::build(seq, templates, strands)?,
            NucleicAcidType::Rna => build_rna(seq, templates, strands)?,
        };

        let mut metadata = HashMap::new();
        metadata.insert(
            "nucleic_acid_type".to_string(),
            match na_type {
                NucleicAcidType::Dna => "dna",
                NucleicAcidType::Rna => "rna",
            }
            .to_string(),
        );
        metadata.insert(
            "strands".to_string(),
            match strands {
                Strands::Single => "single",
                Strands::Double => "double",
            }
            .to_string(),
        );

        let ident = match (na_type, strands) {
            (NucleicAcidType::Dna, Strands::Single) => format!("DNA(ss) {}nt", seq.len()),
            (NucleicAcidType::Dna, Strands::Double) => format!("DNA(ds) {}nt", seq.len()),
            (NucleicAcidType::Rna, Strands::Single) => format!("RNA(ss) {}nt", seq.len()),
            (NucleicAcidType::Rna, Strands::Double) => format!("RNA(ds) {}nt", seq.len()),
        };

        let mut common = MoleculeCommon::new(ident, atoms, bonds, metadata, None);

        common.next_atom_sn = 1;
        common.reassign_sns();

        Ok(Self {
            na_type,
            common,
            residues,
            seq: seq.to_vec(),
            features: Vec::new(),
        })
    }

    /// This wrapper that extracts the AA sequence, then chooses a suitable DNA sequence.
    /// note that there are many possible combinations due to multiple codons corresponding
    /// to some AAs.
    pub fn from_peptide(
        peptide: &MoleculePeptide,
        na_type: NucleicAcidType,
        strands: Strands,
        templates_dna: &HashMap<String, TemplateData>,
        templates_rna: &HashMap<String, TemplateData>,
    ) -> io::Result<Self> {
        let mut seq = Vec::with_capacity(&peptide.residues.len() * 3);
        for res in &peptide.residues {
            let ResidueType::AminoAcid(aa) = res.res_type else {
                continue;
            };

            // We have chosen an arbitrary codon combination for each AA. (i.e. many AAs have multiple ones)
            let codons = &aa.codons()[0];

            for codon in codons {
                seq.push(*codon);
            }
            // Len 2 means a wildcard for the third; we have chosen one arbitrarily.
            if codons.len() == 2 {
                seq.push(A);
            }
        }

        Self::from_seq(&seq, na_type, strands, templates_dna, templates_rna)
    }
}

impl MolGeneric for MoleculeNucleicAcid {
    fn common(&self) -> &MoleculeCommon {
        &self.common
    }

    fn common_mut(&mut self) -> &mut MoleculeCommon {
        &mut self.common
    }

    fn to_ref(&self) -> MolGenericRef<'_> {
        MolGenericRef::NucleicAcid(self)
    }

    fn mol_type(&self) -> MolType {
        MolType::NucleicAcid
    }
}

/// Loads templates from Amber data built into the binary. Returns (DNA, RNA)
pub fn load_na_templates()
-> io::Result<(HashMap<String, TemplateData>, HashMap<String, TemplateData>)> {
    let templates_dna = load_templates(OL24_LIB)?;
    let templates_rna = load_templates(RNA_LIB)?;

    Ok((templates_dna, templates_rna))
}

/// Extract the base atoms from a template. We use hard-coded atom indices for Amber.
/// todo: For RNA, substitute U for T!
pub fn base_from_template(
    template: &TemplateData,
    nt: Nucleotide,
    na_type: NucleicAcidType,
) -> (Vec<Atom>, Vec<Bond>) {
    let (a_names, b_names) = match nt {
        A => {
            let a = vec![
                "N1", "N3", "N6", "N7", "N9", "C2", "C4", "C5", "C6", "C8", "H2", "H8", "H61",
                "H62",
            ];

            let b = vec![
                ("N1", "C2"),
                ("C2", "H2"),
                ("C2", "N3"),
                ("N3", "C4"),
                ("C4", "C5"),
                ("C5", "C6"),
                ("C6", "N1"),
                ("C6", "N6"),
                ("N6", "H61"),
                ("N6", "H62"),
                ("C4", "N9"),
                ("N9", "C8"),
                ("C8", "H8"),
                ("C8", "N7"),
                ("N7", "C5"),
            ];

            (a, b)
        }
        T => {
            // Note: Uracil is similar, but removes the C7 methyl group attached to C5. (Replaced with a single H5)
            let a = match na_type {
                NucleicAcidType::Dna => vec![
                    "N1", "N3", "C2", "C4", "C5", "C6", "C7", "O2", "O4", "H3", "H6", "H71", "H72",
                    "H73",
                ],
                NucleicAcidType::Rna => vec![
                    "N1", "N3", "C2", "C4", "C5", "C6", "O2", "O4", "H3", "H5", "H6",
                ],
            };

            let b = match na_type {
                NucleicAcidType::Dna => vec![
                    ("N1", "C2"),
                    ("C2", "O2"),
                    ("C2", "N3"),
                    ("N3", "H3"),
                    ("N3", "C4"),
                    ("C4", "O4"),
                    ("C4", "C5"),
                    ("C5", "C7"),
                    ("C7", "H71"),
                    ("C7", "H72"),
                    ("C7", "H73"),
                    ("C5", "C6"),
                    ("C6", "H6"),
                    ("C6", "N1"),
                ],
                NucleicAcidType::Rna => vec![
                    ("N1", "C2"),
                    ("C2", "O2"),
                    ("C2", "N3"),
                    ("N3", "H3"),
                    ("N3", "C4"),
                    ("C4", "O4"),
                    ("C4", "C5"),
                    ("C5", "H5"),
                    ("C5", "C6"),
                    ("C6", "H6"),
                    ("C6", "N1"),
                ],
            };

            (a, b)
        }
        C => {
            let a = vec![
                "N1", "N3", "N4", "C2", "C4", "C5", "C6", "O2", "H5", "H6", "H41", "H42",
            ];

            let b = vec![
                ("N1", "C2"),
                ("C2", "O2"),
                ("C2", "N3"),
                ("N3", "C4"),
                ("C4", "N4"),
                ("N4", "H41"),
                ("N4", "H42"),
                ("C4", "C5"),
                ("C5", "H5"),
                ("C5", "C6"),
                ("C6", "H6"),
                ("C6", "N1"),
            ];

            (a, b)
        }
        G => {
            let a = vec![
                "N1", "N2", "N3", "N7", "N9", "C2", "C4", "C5", "C6", "C8", "H1", "H8", "H21",
                "H22", "O6",
            ];

            let b = vec![
                ("N1", "C2"),
                ("C2", "N2"),
                ("N2", "H21"),
                ("N2", "H22"),
                ("C2", "N3"),
                ("N3", "C4"),
                ("C4", "C5"),
                ("C5", "C6"),
                ("C6", "O6"),
                ("C6", "N1"),
                ("N1", "H1"),
                //
                ("C4", "N9"),
                ("N9", "C8"),
                ("C8", "H8"),
                ("C8", "N7"),
                ("N7", "C5"),
            ];

            (a, b)
        }
    };

    // For the smallest: C. DNA.
    let mut atoms = Vec::with_capacity(12);
    let mut bonds = Vec::with_capacity(12);

    for a in a_names {
        atoms.push(template.find_atom_by_name(a).unwrap().into());
    }

    for (a0, a1) in b_names {
        let atom_0_sn = template.find_atom_by_name(a0).unwrap().serial_number;
        let atom_1_sn = template.find_atom_by_name(a1).unwrap().serial_number;

        // Todo: Aromatics etc A/R too
        let bond_type = if a0.contains("O") || a1.contains("O") {
            BondType::Double
        // } else if a0 ==
        } else {
            BondType::Single
        };

        // We will fill out indices later.
        bonds.push(Bond::new_basic(atom_0_sn, atom_1_sn, bond_type));
    }

    (atoms, bonds)
}

pub fn backbone_from_template(
    template: &TemplateData,
    nt: Nucleotide,
    na_type: NucleicAcidType,
) -> (Vec<Atom>, Vec<Bond>) {
    let (base_atoms, _) = base_from_template(template, nt, na_type);
    let base_atom_sns: Vec<_> = base_atoms.iter().map(|a| a.serial_number).collect();

    // todo: Incorrect capacity for backbone.
    let mut atoms = Vec::with_capacity(12);
    let mut bonds = Vec::with_capacity(12);

    for a in &template.atoms {
        if !base_atom_sns.contains(&a.serial_number) {
            atoms.push(a.into());
        }
    }

    let bb_atom_sns: Vec<_> = atoms.iter().map(|a: &Atom| a.serial_number).collect();

    for b in &template.bonds {
        // This && check excludes the bond connecting the BB to the base.
        if bb_atom_sns.contains(&b.atom_0_sn) && bb_atom_sns.contains(&b.atom_1_sn) {
            // We will fill out indices later.
            bonds.push(Bond::new_basic(b.atom_0_sn, b.atom_1_sn, BondType::Single));
        }
    }

    (atoms, bonds)
}
