# Parse Quantum Espresso Files
import xml.etree.ElementTree as ET
import numpy as np
from scipy.io import FortranFile

HARTREE2EV =  27.2114079527

class Bands:
    def tpiba2crystal(self):
        return np.matvec(np.linalg.inv(self.reclat.T),self.kpts)
    
    def __init__(self, tr_mat, prefix='pwscf',outdir='./tmp'):
        self.prefix = prefix
        self.outdir = outdir
        self.tr_mat = tr_mat

        tree = ET.parse(f'{outdir}/{prefix}.save/data-file-schema.xml')
        root = tree.getroot()
        self.input = root.find("input")
        outp = root.find("output")
        self.bandstr = outp.find("band_structure")
        self.spinor = (self.bandstr.find("noncolin").text == 'true')
        self.nbnd = int(self.bandstr.find("nbnd").text)
        self.nk = int(self.bandstr.find("starting_k_points").find("nk").text)

        self.reclat = [] 
        for i in range(3):
            self.reclat.append(outp.find("basis_set").find("reciprocal_lattice").find(f'b{i+1}').text.split())
        self.reclat = np.array(self.reclat,dtype='float')

        self.kpts = []
        for i in self.bandstr.find("starting_k_points").findall("k_point"):
            self.kpts.append(np.array(i.text.split(),dtype=float))
        self.fermi = float(self.bandstr.find("fermi_energy").text)* HARTREE2EV # Convert from Hartree to eV
        
        self.kpts = self.tpiba2crystal()



    def load_WF(self,ik):
        '''
        Load wavefunction from wfc{ik}.dat files in prefix.save
        
        ik: k-index

        Return
        evc: plane-wave coefficients 
        mill: G vectors
        '''
        with FortranFile(f'{self.outdir}/{self.prefix}.save/wfc{ik}.dat', 'r') as f: 
            rec= f.read_record(np.int32,  np.dtype(('float64', 3)),np.int32, np.int32, np.float64)
            ik = rec[0][0]
            xk = rec[1]
            ispin = rec[2][0]
            gamma_only = (rec[3][0] == 1)
            scalef = rec[4][0]
            
            rec= f.read_record(np.dtype(('int32',4)))
            ngw = rec[0]
            igwx = rec[1]
            npol = rec[2]
            nbnd = rec[3] 

            b = f.read_record(np.dtype(('int32',3))) #reciprocal lattice

            mill = f.read_record(np.dtype(('int32', 3*igwx)))
            mill = mill.reshape( (igwx, 3) ) 
            evc = np.zeros( (nbnd, npol*igwx), dtype="complex128")
            for i in range(nbnd):
                evc[i,:] = f.read_record(np.dtype(('complex128',npol*igwx)))

        return evc, mill

    def load_energy(self,ik):
        return np.array(self.bandstr.findall("ks_energies")[ik-1].find('eigenvalues').text.split(),
                        dtype=float) * HARTREE2EV
'''
test = Bands(prefix='g')
WF = test.loadWF(1)

print(WF.shape)

weight = np.sum(np.abs(WF)**2, axis=1)

print(np.min(weight),np.max(weight))
'''