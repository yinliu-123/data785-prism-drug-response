"""XGDP author-code atom featurization, preserved verbatim.

Source: Reference/XGDP_source/utils_preproc.py (SCSE-Biomedical-Computing-Group/XGDP).
Preserves Python tuple hashing, neighbor sorting by identifier, abs(hash),
and right-zero padding. radius=4 yields identifiers for radii 0 through 3.
This is not RDKit's standard Morgan fingerprint implementation.
"""
import numpy as np
from rdkit import Chem

def atom_features_X(atom):

    return np.array(one_of_k_encoding_unk_X(atom.GetSymbol(), ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown']) +

                    one_of_k_encoding_X(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +

                    one_of_k_encoding_unk_X(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +

                    one_of_k_encoding_unk_X(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +

                    [atom.GetIsAromatic()])

def one_of_k_encoding_X(x, allowable_set):

    if x not in allowable_set:

        raise Exception(

            "input {0} not in allowable set{1}:".format(x, allowable_set))

    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk_X(x, allowable_set):

    """Maps inputs not in the allowable set to the last element."""

    if x not in allowable_set:

        x = allowable_set[-1]

    return list(map(lambda s: x == s, allowable_set))

def get_ecfp_identifiers(smiles, radius):

    """

        Returns the ECFP hashed value for a given smiles

        Input:

            smiles (str) : Smiles in string format

            radius (int) : Radius of ECFP, For ECFP6 Radius = 3

        Output:

            atomIndex_hash_1 (Dictionary) : Keys - Atom index, Values - List containing radius number of hash values,

    """

    mol = Chem.MolFromSmiles(smiles)

    bond_types = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]

    atomIndex_hash_1 = {}



    for atom in mol.GetAtoms():

        temp = (atom.GetDegree(), atom.GetTotalValence()-atom.GetTotalNumHs(), atom.GetAtomicNum(),

                int(atom.GetMass()), atom.GetFormalCharge(), atom.GetTotalNumHs(), int(atom.GetIsAromatic()))

        hs = hash(temp)

        atomIndex_hash_1[atom.GetIdx()] = [hs]

    for i in range(radius-1):       # should not minus 1??

        l1 = []

        for atom_idx, hash_stack in atomIndex_hash_1.items():

            this_l = []

            hsh = hash_stack[-1]

            this_atom = mol.GetAtoms()[atom_idx]

            this_l.append(i+1)

            this_l.append(hsh)



            neighs_l = []

            for neigh in this_atom.GetNeighbors():

                neigh_idx = neigh.GetIdx()

                bd = [b for b in this_atom.GetBonds()]

                this_bond = mol.GetBondBetweenAtoms(

                    this_atom.GetIdx(), (neigh.GetIdx()))

                this_bond_type = str(this_bond.GetBondType())

                this_bnum = bond_types.index(this_bond_type) + 1

                neighs_l.append((this_bnum, atomIndex_hash_1[neigh_idx][i]))

            neighs_l.sort(key=lambda x: x[1])

            for tup in neighs_l:

                this_l.append(tup[0])

                this_l.append(tup[1])

            l1.append(this_l)

            atomIndex_hash_1[atom_idx].append(hash(tuple(this_l)))

    return atomIndex_hash_1

def get_ecfp_node_features(smiles, radius, use_radius=None, do_ordinary_atom_feat=False):

    """

        Returns the ECFP atom features for each atom in given smiles in form of a list of numpy arrays

        Input:

            smiles (str) : Smiles in string format

            radius (int) : Radius of ECFP, For ECFP6 Radius = 3

            use_radius (int) : only considers the ECFP value of fixed radius

        Output:

            features (list) : List of numpy arrays containing atom features

    """

    identifiers = get_ecfp_identifiers(smiles, radius)

    features = []

    for atomidx, ecfp_list in identifiers.items():

        if (use_radius != None):

            ecfp_list = [ecfp_list[use_radius-1]]



        bin_ecfp = ""

        for i, this_ecfp in enumerate(ecfp_list):

            bin_ecfp = bin_ecfp + bin(abs(this_ecfp)).replace("0b", "")

            bin_len = len(bin_ecfp)

            for bit in range(bin_len, int((i+1)*64)):

                bin_ecfp = bin_ecfp + "0"

        feature = np.array([int(char)

                           for char in bin_ecfp])  # .astype("uint8")



        if do_ordinary_atom_feat:

            mol = Chem.MolFromSmiles(smiles)

            atom = mol.GetAtoms()[atomidx]

            ordinary_feature = atom_features_X(atom)

            # print(feature)

            # print(ordinary_feature)

            feature = np.concatenate((feature, ordinary_feature), axis=0)

            # print(feature)

        features.append(feature)

    return features
