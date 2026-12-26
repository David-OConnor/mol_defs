//! Side-chain replacement in the current coordinate frame.

use super::*;

/// Reuse the terminal template of the original residue.
fn replacement_template(
    templates: &AminoAcidTemplates,
    aa: AminoAcid,
    end: ResidueEnd,
) -> io::Result<&TemplateData> {
    let name = amber_name(aa)?;

    match end {
        ResidueEnd::Internal => get_template(&templates.internal, name),
        ResidueEnd::NTerminus => get_template(&templates.n_terminus, &format!("N{name}")),
        ResidueEnd::CTerminus => get_template(&templates.c_terminus, &format!("C{name}")),
        ResidueEnd::Hetero => Err(invalid("Choose a peptide residue.")),
    }
}

struct Replacement {
    atoms: Vec<AtomGeneric>,
    bonds: Vec<BondGeneric>,
}

fn build_replacement(
    protein: &MoleculePeptide,
    index: usize,
    new_aa: AminoAcid,
    replace_nh2: bool,
    templates: &AminoAcidTemplates,
    next_sn: &mut u32,
    obstacles: &[AtomGeneric],
) -> io::Result<Replacement> {
    let res = &protein.residues[index];
    let ResidueType::AminoAcid(old_aa) = res.res_type else {
        return Err(invalid("Choose an amino acid."));
    };

    let common = &protein.common;
    let chain = res
        .atoms
        .first()
        .and_then(|&i| common.atoms[i].chain)
        .ok_or_else(|| invalid("The residue has no chain."))?;
    let mut old = HashMap::new();
    let mut previous = None;
    for &i in &res.atoms {
        let a = &common.atoms[i];
        if a.chain != Some(chain) || a.hetero {
            return Err(invalid("Choose a non-hetero residue in one chain."));
        }

        let name = a
            .type_in_res
            .as_ref()
            .ok_or_else(|| invalid("Unnamed protein atom."))?
            .to_string();
        if old
            .insert(name.clone(), (a.serial_number, common.atom_posits[i]))
            .is_some()
        {
            return Err(invalid(format!(
                "Multiple {name} atoms. Resolve alternate conformations first."
            )));
        }

        for &j in &common.adjacency_list[i] {
            let b = &common.atoms[j];
            if b.residue == Some(index) {
                continue;
            }

            match (name.as_str(), &b.type_in_res) {
                ("N", Some(AtomTypeInRes::C)) => previous = Some(common.atom_posits[j]),
                ("C", Some(AtomTypeInRes::N)) => (),
                _ => {
                    return Err(invalid(format!(
                        "{name} is cross-linked to another residue. Resolve the link before substitution."
                    )));
                }
            }
        }
    }

    let required = |name: &str| {
        old.get(name)
            .map(|v| v.1)
            .ok_or_else(|| invalid(format!("Missing backbone atom {name}.")))
    };
    let (n, ca, c) = (required("N")?, required("CA")?, required("C")?);
    required("O")?;

    let single = protein.chains[chain].residues.len() == 1 && old.contains_key("OXT");
    let zwit;
    let template = if single {
        zwit = zwitterion(new_aa, templates)?;
        &zwit
    } else {
        replacement_template(templates, new_aa, res.end)?
    };

    let tc = posit(template, "CA")?;
    let tn = posit(template, "N")?;
    let source = frame(tn - tc, posit(template, "C")? - tc)?;
    let dest = frame(n - ca, c - ca)?;
    let transform = |p: Vec3| {
        let v = p - tc;

        ca + dest[0] * v.dot(source[0]) + dest[1] * v.dot(source[1]) + dest[2] * v.dot(source[2])
    };

    // Transfer the guanidinium / urea rotamer, including the orientation of the terminal NH2.
    use AminoAcid::{Arg, Cit, Pro};
    let isostere = matches!((old_aa, new_aa), (Arg, Cit) | (Cit, Arg))
        && [
            "CB",
            "CG",
            "CD",
            "NE",
            "CZ",
            "NH2",
            if old_aa == Arg { "NH1" } else { "OZ" },
        ]
        .iter()
        .all(|&name| old.contains_key(name));
    if replace_nh2 && old_aa == Arg && new_aa == Cit {
        if !isostere {
            return Err(invalid(
                "Cannot swap terminal groups on an incomplete arginine.",
            ));
        }

        for (a, b) in [("NH1", "NH2"), ("HH11", "HH21"), ("HH12", "HH22")] {
            let first = old.remove(a);
            if let Some(second) = old.remove(b) {
                old.insert(a.into(), second);
            }

            if let Some(first) = first {
                old.insert(b.into(), first);
            }
        }
    }

    let mut atoms = Vec::with_capacity(template.atoms.len());
    for t in &template.atoms {
        let name = atom_name(t)?;
        let mut atom = t.clone();
        atom.type_in_res = Some(name.parse()?);
        atom.posit = transform(t.posit);
        let keep = matches!(
            name,
            "N" | "CA" | "C" | "O" | "OXT" | "H" | "HA" | "H1" | "H2" | "H3"
        );
        if let Some(&(sn, p)) = old.get(name).filter(|_| keep || isostere) {
            atom.posit = p;
            atom.serial_number = sn;
        } else {
            *next_sn = next_sn
                .checked_add(1)
                .ok_or_else(|| invalid("Atom serial overflow."))?;
            atom.serial_number = *next_sn;

            if name == "H"
                && let Some(prev) = previous
            {
                atom.posit = n
                    - ((prev - n).to_normalized() + (ca - n).to_normalized()).to_normalized()
                        * 1.01;
            }
        }

        atoms.push(atom);
    }

    let mut adj = vec![Vec::new(); atoms.len()];
    let mut bonds = Vec::new();
    for b in &template.bonds {
        let i = template
            .find_atom_i_by_sn(b.atom_0_sn)
            .ok_or_else(|| invalid("Invalid template bond"))?;
        let j = template
            .find_atom_i_by_sn(b.atom_1_sn)
            .ok_or_else(|| invalid("Invalid template bond"))?;
        adj[i].push(j);
        adj[j].push(i);
        bonds.push(new_bond(
            b.bond_type,
            atoms[i].serial_number,
            atoms[j].serial_number,
        ));
    }

    if isostere {
        let (_, cz) = old["CZ"];
        let tip = if old_aa == Arg { "NH1" } else { "OZ" };
        let dir = (old[tip].1 - cz).to_normalized();
        let name = if new_aa == Cit { "OZ" } else { "NH1" };
        let i = template
            .find_atom_i_by_name(name)
            .ok_or_else(|| invalid("Missing terminal atom"))?;
        atoms[i].posit = cz + dir * if new_aa == Cit { 1.23 } else { 1.33 };

        // Rebuild any missing hydrogens in the parent's local frame.
        for (i, t) in template.atoms.iter().enumerate() {
            if t.element != Element::Hydrogen
                || old.contains_key(atom_name(t)?)
                || adj[i].len() != 1
            {
                continue;
            }

            let parent = adj[i][0];
            let heavy = |j: usize| template.atoms[j].element != Element::Hydrogen;
            let Some(first) = adj[parent].iter().copied().find(|&j| heavy(j)) else {
                continue;
            };
            let Some(second) = adj[parent]
                .iter()
                .chain(&adj[first])
                .copied()
                .find(|&j| j != parent && j != first && heavy(j))
            else {
                continue;
            };
            let basis = |a: &[AtomGeneric]| {
                frame(
                    a[first].posit - a[parent].posit,
                    a[second].posit - a[parent].posit,
                )
            };
            let (f, g) = (basis(&template.atoms)?, basis(&atoms)?);
            let d = t.posit - template.atoms[parent].posit;
            atoms[i].posit =
                atoms[parent].posit + g[0] * d.dot(f[0]) + g[1] * d.dot(f[1]) + g[2] * d.dot(f[2]);
        }
    }

    if new_aa == Pro
        && let Some(prev) = previous
    {
        let cd = atoms
            .iter()
            .find(|a| a.type_in_res == Some(AtomTypeInRes::CD))
            .unwrap()
            .posit;
        if (bond_angle(prev, n, cd).to_degrees() - 125.).abs() > 25. {
            return Err(invalid(
                "The backbone cannot accommodate a proline ring without moving. Choose a different site.",
            ));
        }
    }

    relax(&mut atoms, &adj, obstacles, isostere)?;
    if atoms
        .iter()
        .any(|a| !a.posit.magnitude_squared().is_finite())
    {
        return Err(invalid("Cannot place atoms on a degenerate backbone."));
    }

    Ok(Replacement { atoms, bonds })
}

/// Rotamer search and local steric relaxation. Keep bond lengths and angles fixed.
fn relax(
    atoms: &mut [AtomGeneric],
    adj: &[Vec<usize>],
    obstacles: &[AtomGeneric],
    preserve: bool,
) -> io::Result<()> {
    let find = |name| {
        atoms
            .iter()
            .position(|a| a.type_in_res_general.as_deref() == Some(name))
    };
    let (Some(ca), Some(cb)) = (find("CA"), find("CB")) else {
        return Ok(());
    };

    let side = downstream(adj, cb, ca);
    if side
        .iter()
        .any(|&i| atoms[i].type_in_res == Some(AtomTypeInRes::N))
    {
        return Ok(()); // Proline ring.
    }

    let near: Vec<_> = obstacles
        .iter()
        .filter(|a| (a.posit - atoms[ca].posit).magnitude_squared() < 121.)
        .collect();
    let pairs: Vec<_> = side
        .iter()
        .flat_map(|&i| {
            let skip = within_3_bonds(adj, i);
            (0..atoms.len())
                .filter(move |&j| !skip.contains(&j))
                .map(move |j| (i, j))
        })
        .collect();
    let score = |a: &[AtomGeneric]| {
        let external = side
            .iter()
            .map(|&i| near.iter().map(|b| clash_penalty(&a[i], b)).sum::<f64>())
            .sum::<f64>();

        external
            + pairs
                .iter()
                .map(|&(i, j)| clash_penalty(&a[i], &a[j]))
                .sum::<f64>()
    };

    let mut axes = vec![(ca, cb, side.clone())];
    for &i in &side {
        if atoms[i].element != Element::Carbon || adj[i].len() != 4 {
            continue;
        }

        for &j in &adj[i] {
            if atoms[j].element == Element::Hydrogen || adj[j].len() < 2 {
                continue;
            }

            let branch = downstream(adj, j, i);
            if !branch.contains(&ca) && !branch.contains(&i) {
                axes.push((i, j, branch));
            }
        }
    }

    for step in [120_f64, 15., 5., 2.] {
        if preserve && step > 5. {
            continue;
        }

        for (i, j, branch) in &axes {
            let pivot = atoms[*j].posit;
            let axis = pivot - atoms[*i].posit;
            if axis.magnitude_squared() < 1e-10 {
                return Err(invalid("Degenerate side-chain bond."));
            }

            let initial = score(atoms);
            if initial < 1e-9 {
                break;
            }

            let mut best = (initial, 0.);
            for angle in [step.to_radians(), -step.to_radians()] {
                rotate_about(atoms, branch, pivot, axis, angle);
                let penalty = score(atoms);
                if penalty < best.0 - 1e-7 {
                    best = (penalty, angle);
                }
                rotate_about(atoms, branch, pivot, axis, -angle);
            }

            rotate_about(atoms, branch, pivot, axis, best.1);
        }
    }

    Ok(())
}

impl MoleculePeptide {
    /// Match visible copies, allowing for unresolved residues at either end.
    pub fn equivalent_residues(&self, index: usize) -> Vec<usize> {
        let Some(r) = self.residues.get(index) else {
            return Vec::new();
        };
        let Some(chain) = r.atoms.first().and_then(|&i| self.common.atoms[i].chain) else {
            return vec![index];
        };

        let sequence = |c: usize| {
            self.chains[c]
                .residues
                .iter()
                .copied()
                .filter_map(|i| {
                    let ResidueType::AminoAcid(aa) = self.residues[i].res_type else {
                        return None;
                    };

                    Some((i, aa))
                })
                .collect::<Vec<_>>()
        };
        let source = sequence(chain);
        let Some(pos) = source.iter().position(|&(i, _)| i == index) else {
            return vec![index];
        };

        let numbered: HashMap<_, _> = source
            .iter()
            .map(|&(i, aa)| (self.residues[i].serial_number, aa))
            .collect();
        let mut result = vec![index];
        for (other, c) in self.chains.iter().enumerate() {
            if other == chain || !c.visible {
                continue;
            }

            let candidate = sequence(other);
            if candidate.iter().map(|v| v.1).eq(source.iter().map(|v| v.1)) {
                result.push(candidate[pos].0);
                continue;
            }

            // For unequal lengths require a unique numbered match, no conflicts and >=90% coverage.
            let mut overlap = 0;
            let mut equivalent = None;
            let mut seen = HashSet::new();
            let matches = candidate.iter().all(|&(i, aa)| {
                let sn = self.residues[i].serial_number;
                if !seen.insert(sn) {
                    return false;
                }

                if sn == r.serial_number {
                    equivalent = Some(i);
                }

                let Some(expected) = numbered.get(&sn) else {
                    return true;
                };
                overlap += 1;

                aa == *expected
            });

            if matches
                && numbered.len() == source.len()
                && overlap * 10 >= source.len().max(candidate.len()) * 9
                && let Some(i) = equivalent
            {
                result.push(i);
            }
        }

        result
    }

    /// Build a copy in scene coordinates. For Arg to Cit, replace NH1 unless replace_nh2 is set.
    pub fn substituted(
        &self,
        sites: &[usize],
        aa: AminoAcid,
        replace_nh2: bool,
        templates: &AminoAcidTemplates,
        ligands: &[AtomGeneric],
        ident: String,
    ) -> io::Result<Self> {
        let old = &self.common;
        if sites.is_empty()
            || sites.iter().any(|&i| i >= self.residues.len())
            || old.atom_posits.len() != old.atoms.len()
            || old.adjacency_list.len() != old.atoms.len()
        {
            return Err(invalid("Missing residue or incomplete protein geometry."));
        }

        let mut next_sn = old
            .atoms
            .iter()
            .map(|a| a.serial_number)
            .max()
            .unwrap_or_default();
        let atoms: Vec<_> = old
            .atoms
            .iter()
            .zip(&old.atom_posits)
            .map(|(a, &p)| AtomGeneric {
                posit: p,
                ..a.to_generic()
            })
            .collect();
        let mut residues: Vec<_> = self.residues.iter().map(|r| r.to_generic()).collect();
        let mut chains: Vec<_> = self.chains.iter().map(|c| c.to_generic()).collect();
        let mut removed = HashSet::new();
        let mut new_bonds = Vec::new();
        let mut replacements = HashMap::new();
        let mut obstacles = ligands.to_vec();
        for (i, a) in old.atoms.iter().enumerate() {
            if a.residue.is_some_and(|r| sites.contains(&r)) {
                removed.insert(a.serial_number);
            } else if a.chain.is_none_or(|c| self.chains[c].visible) {
                obstacles.push(atoms[i].clone());
            }
        }

        for c in &mut chains {
            c.atom_sns.clear();
        }

        let mut changed = HashSet::new();
        for &index in sites {
            if !changed.insert(index) {
                return Err(invalid("Duplicate substitution site."));
            }

            let mut replacement = build_replacement(
                self,
                index,
                aa,
                replace_nh2,
                templates,
                &mut next_sn,
                &obstacles,
            )?;
            let r = &mut residues[index];
            r.res_type = ResidueType::AminoAcid(aa);
            r.atom_sns = replacement.atoms.iter().map(|a| a.serial_number).collect();

            // Use only template edges. A close contact must never create a new covalent bond.
            let orders: HashMap<_, _> = create_bonds(&replacement.atoms)
                .into_iter()
                .map(|b| {
                    let (x, y) = (b.atom_0_sn, b.atom_1_sn);

                    ((x.min(y), x.max(y)), b.bond_type)
                })
                .collect();
            for b in &mut replacement.bonds {
                let (x, y) = (b.atom_0_sn, b.atom_1_sn);
                if let Some(&order) = orders.get(&(x.min(y), x.max(y))) {
                    b.bond_type = order;
                }
            }

            obstacles.extend_from_slice(&replacement.atoms);
            replacements.insert(index, replacement.atoms);
            new_bonds.extend(replacement.bonds);
        }

        for b in &old.bonds {
            let internal = old.atoms[b.atom_0].residue == old.atoms[b.atom_1].residue;
            if !internal || !removed.contains(&b.atom_0_sn) {
                new_bonds.push(b.to_generic());
            }
        }

        // Keep residue order for CIF readers that infer the termini from the first and last sites.
        let mut ordered = Vec::with_capacity(atoms.len());
        for (a, previous) in atoms.into_iter().zip(&old.atoms) {
            let start = ordered.len();
            if let Some(i) = previous.residue
                && let Some(group) = replacements.remove(&i)
            {
                ordered.extend(group);
            } else if !removed.contains(&a.serial_number) {
                ordered.push(a);
            }

            if let Some(c) = previous.chain {
                chains[c]
                    .atom_sns
                    .extend(ordered[start..].iter().map(|a| a.serial_number));
            }
        }

        let atoms = ordered;
        let (atoms, bonds, mut residues, mut chains) =
            init_bonds_chains_res(&atoms, &new_bonds, &residues, &chains, &[])?;
        for (i, (r, old)) in residues.iter_mut().zip(&self.residues).enumerate() {
            r.active_site = old.active_site;
            if !changed.contains(&i) {
                r.dihedral = old.dihedral.clone();
            }
        }
        for (c, old) in chains.iter_mut().zip(&self.chains) {
            c.visible = old.visible;
        }

        let mut result = Self::new(ident, atoms, bonds, chains, residues, HashMap::new(), None);
        result.common.update_next_sn();
        result.common.notes = self.common.notes.clone();
        result.secondary_structure = self.secondary_structure.clone();
        result.hidden_residues = self.hidden_residues.clone();
        for i in sites {
            result.hidden_residues.remove(i);
        }

        Ok(result)
    }
}
