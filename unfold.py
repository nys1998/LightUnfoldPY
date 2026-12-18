import numpy as np
from ParseQE import Bands
import sys 
def Generate_kpts_from_path(paths,weights):
    '''
    Generate primitive cell kpoints from a provided kpaths and weights
    
    :param paths: an array containing n > 1 kpoints [x,y,z] in crystal coordinate (not tpiba)
    :param weights: an array containing n-1 weights. The total number of kpoints generated is sum(weights)+1 
    :return: an array containing the generated kpoints
    '''
    paths = np.array(paths,dtype=float)
    kpc = []
    for i in range(len(paths)):
        kpc.append(paths[i])
        if  i == len(paths) - 1:
            break
        if weights[i] <= 1 :
            continue
        else:
            d = (paths[i+1]-paths[i])/(weights[i])
            for j in range(weights[i]-1):
                kpc.append(paths[i]+d*(j+1))
    return kpc


def is_round(A, prec=1e-8):
    """
    Modified from irrep 

    Returns `True` if all values in A are integers.

    Parameters
    ----------
    A : array
        `array` for which the check should be done.
    prec : float, default=1e-14 (machine precision).
        Threshold to apply.

    Returns
    -------
    bool
        `True` if all elements are integers, `False` otherwise.
    """
    return (np.linalg.norm(A - np.round(A),axis=1) < prec)

def matvec(mat,vec):
    out = []
    mat = np.array(mat)
    vec = np.array(vec)
    if len(vec.shape) == 1:
        return mat.dot(vec)
    for i in vec:
        out.append(mat.dot(i))
    return np.array(out)


def Generate_Klist_sc(klist_pc,tr_mat):
    '''
    Generate (unique) Supercell K-points from primitive-cell k-points
    Also include the mapping of k -> K points

    return K points, mapping
     '''
    KList = matvec(tr_mat, klist_pc) % 1.0
    return np.unique(KList,axis=0,)

def Print_kpt(klist,name):
    with open(name,'w') as f:
        f.write('K_POINTS {crystal}\n')
        f.write(f'{len(klist)}\n')
        for i in klist:
            f.write(f'{i[0]:.8f} {i[1]:.8f} {i[2]:.8f} 1\n')

class Unfold:
    def __init__(self, prefix, tr_mat, klist_pc, outdir = './tmp',band_ordered=False):
        '''
        Initialize Unfold class
        
        :param prefix: prefix as defined in QE input
        :param tr_mat: Transformation matrix, or also known as the supercell size (if diagonal)
        :param klist_pc: List of k-points in the primitive cell
        :param outdir: Directory for the QE outdir
        '''
        self.klist_pc = klist_pc
        self.tr_mat = tr_mat
        self.Bands = Bands(tr_mat=tr_mat, prefix=prefix, outdir = outdir)
        self.KList_sc, self.kK_map = self.Generate_Klist_sc()
        #self.sec_map = self.Match_Kpt()
        #self.band_connect(1,2)
        self.do(band_ordered=band_ordered)

    def Generate_Klist_sc(self):
        '''
        Generate (unique) Supercell K-points from primitive-cell k-points 
        Also include the mapping of k -> K points

        return K points, mapping
        '''
        KList = matvec(self.tr_mat, self.klist_pc) % 1.0
        return np.unique(KList,axis=0,return_inverse=True)
    
    def Match_Kpt(self):
        sec_map = []
        for i in self.KList_sc:
            sec_map.append(np.where(np.all(np.isclose(self.Bands.kpts,i),axis=1))[0][0])
        assert np.shape(sec_map)[0] == np.shape(self.KList_sc)[0]
        return sec_map
    
    # def Compute_Spectral_k(self, k_pc, ik,updw=''):
    #     WF, G = self.Bands.load_WF(ik=ik,updw=updw)
    #     inv_tr_mat = np.linalg.inv(self.tr_mat)
    #     mask = np.where(is_round(matvec(inv_tr_mat,G)+k_pc-matvec(inv_tr_mat,self.KList_sc[ik-1])))[0]
    #     print(k_pc,ik,mask.shape)
    #     return np.sum(np.abs(WF[:,mask])**2, axis=1)
    
    def Compute_Spectral_k(self, k_pc, ik, updw=''):
        WF, G = self.Bands.load_WF(ik=ik, updw=updw)
        G    = np.asarray(G, dtype=float)                 # integer Miller, cast
        tr   = np.asarray(self.tr_mat, dtype=float)
        inv_tr = np.linalg.inv(tr)                        # NOTE: matvec transposes internally
        K_sc = np.asarray(self.KList_sc[ik-1], dtype=float)
        k_pc = np.asarray(k_pc, dtype=float)

        # (K_sc + G) @ M^{-T}  -  k_pc   must be integer
        test = matvec(inv_tr, K_sc + G) - k_pc
        mask = np.where(np.linalg.norm(test - np.round(test), axis=1) < 1e-6)[0]
        print(f"ik={ik} k={k_pc} nG={len(G)} mask={len(mask)}")
        return np.sum(np.abs(WF[:, mask])**2, axis=1)
    
    def do(self,band_ordered=False):
        temp = np.linalg.norm(matvec(self.Bands.reclat.T,self.klist_pc-np.roll(self.klist_pc,shift=-1,axis=0)),axis=1)
        kline = [(0 + np.sum(temp[:m])) for m in range(0,len(temp))]
        
        if self.Bands.lsda == False:
            weight = []
            energy = []
            for ind, k in enumerate(self.klist_pc):
                ik =self.kK_map[ind]+1
                energy.append(self.Bands.load_energy(ik))
                weight.append(self.Compute_Spectral_k(k_pc=k,ik=ik))
            self.write_band(kline,energy,weight,band_ordered=band_ordered)
        else:
            weight_up = []
            weight_dw = []
            energy_up = []
            energy_dw = []
            for ind, k in enumerate(self.klist_pc):
                ik =self.kK_map[ind]+1
                temp_up = []
                temp_dw = []
                for i, E in enumerate(self.Bands.load_energy(ik)):
                    if i % 2 == 0:
                        temp_up.append(E)
                    else:
                        temp_dw.append(E)
                energy_up.append(temp_up)
                energy_dw.append(temp_dw)
                weight_up.append(self.Compute_Spectral_k(k_pc=k,ik=ik,updw='up'))
                weight_dw.append(self.Compute_Spectral_k(k_pc=k,ik=ik,updw='dw'))
            self.write_band(kline,energy_up,weight_up,band_ordered=band_ordered,name='unfolded_up.dat')
            self.write_band(kline,energy_dw,weight_dw,band_ordered=band_ordered,name='unfolded_dw.dat')
        

    def write_band(self,kline, energy,weight,band_ordered=False,name= 'unfolded_bands.dat'):
        if band_ordered== True:
            with open(name,'w') as f:
                f.write('ik\tkpt(A^-1)\tEnergy(eV)\tWeight\n')
                for j in range(self.Bands.nbnd):
                    for i in range(len(kline)):
                        f.write(f'{i+1}\t{kline[i]:.6f}\t{energy[i][j]:.6f}\t{weight[i][j]:.6f}\n')
                    f.write('\n')
        else:
            with open(name,'w') as f:
                f.write('ik\tkpt(A^-1)\tEnergy(eV)\tWeight\n')
                for i in range(len(kline)):
                    for j in range(self.Bands.nbnd):
                        f.write(f'{i+1}\t{kline[i]:.6f}\t{energy[i][j]:.6f}\t{weight[i][j]:.6f}\n')

    def band_connect(self,n,m):
        band_n=self.Bands.load_WF(ik=n)
        band_m=self.Bands.load_WF(ik=m)
        if band_n[1].shape[0] >= band_m[1].shape[0]:
            nG = band_m[1].shape[0]
        else:
            nG = band_n[1].shape[0]
        return np.sum(np.abs(matvec(band_m[0][:][:nG],band_n[0][0][:nG]))**2, axis=1)

       
tr_mat =[[0,0,-1],[-1,0,1],[-1,3,-1]]
path = [
    [0.0,   0.0,   0.0  ],  # G (Γ)
    [0.5,   0.0,   0.5  ],  # X
    [0.5,   0.25,  0.75 ],  # W
    [0.5,   0.5,   0.5  ],  # L
    [0.0,   0.0,   0.0  ],  # G (Γ)
    [0.375, 0.375, 0.75 ]   # K
]
# Segment lengths (in 2π/a): G-X (1.00), X-W (0.50), W-L (0.71), L-G (0.87), G-K (1.06)
weights = [20, 10, 14, 25, 21]
pc = Generate_kpts_from_path(paths=path,weights=weights)
Print_kpt(pc,name='kpt_pc')
print("Primitive cell KPaths written to kpt_pc")

sc = Generate_Klist_sc(pc,tr_mat)
Print_kpt(sc,name='kpt_sc')
print("Primitive cell KPaths written to kpt_sc")

RUN = (len(sys.argv)>1)
if RUN:
    band = Unfold('SnTe',tr_mat=tr_mat,klist_pc=pc,band_ordered=True)
#test = Unfold(prefix='g_nc',tr_mat=tr_mat,klist_pc=klist_pc,band_ordered=False)

