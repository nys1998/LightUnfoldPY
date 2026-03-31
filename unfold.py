import numpy as np
from ParseQE import Bands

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

# path = [[0,-1/2,0], [0,0,0],[1/3,-2/3,0]] 
# # Number of k-points in each path segments. or, one single number if they are same.
# weights = [10,10]
# pc = Generate_kpts_from_path(paths=path,weights=weights)
# for i in pc:
#     print(i)
# print('len: ',len(pc))
# pass

def is_round(A, prec=1e-14):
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
    
    def Compute_Spectral_k(self, k_pc, ik):
        WF, G = self.Bands.load_WF(ik=ik)
        inv_tr_mat = np.linalg.inv(self.tr_mat)
        mask = np.where(is_round(matvec(inv_tr_mat,G)+k_pc-matvec(inv_tr_mat,self.KList_sc[ik-1])))[0]
        print(k_pc,ik,mask.shape)
        return np.sum(np.abs(WF[:,mask])**2, axis=1)
    
    def do(self,band_ordered=False):
        weight = []
        energy = []
        temp = np.linalg.norm(matvec(self.Bands.reclat.T,klist_pc-np.roll(klist_pc,shift=-1,axis=0)),axis=1)
        kline = [(0 + np.sum(temp[:m])) for m in range(0,len(temp))]
        for ind, k in enumerate(klist_pc):
            ik =self.kK_map[ind]+1
            energy.append(self.Bands.load_energy(ik))
            weight.append(self.Compute_Spectral_k(k_pc=k,ik=ik))
        if band_ordered== True:
            with open('unfolded_bandstructure_bo.dat','w') as f:
                f.write('ik\tkpt(A^-1)\tEnergy(eV)\tWeight\n')
                for j in range(self.Bands.nbnd):
                    for i in range(len(kline)):
                        f.write(f'{i+1}\t{kline[i]:.6f}\t{energy[i][j]:.6f}\t{weight[i][j]:.6f}\n')
                    f.write('\n')
        else:
            with open('unfolded_bandstructure.dat','w') as f:
                f.write('ik\tkpt(A^-1)\tEnergy(eV)\tWeight\n')
                for i in range(len(kline)):
                    for j in range(self.Bands.nbnd):
                        f.write(f'{i+1}\t{kline[i]:.6f}\t{energy[i][j]:.6f}\t{weight[i][j]:.6f}\n')

            # TODO: Write data in band-by-band also,     make it a standalone function???
            # TODO: Consider making plots??
            # TODO: Projection??

    def band_connect(self,n,m):
        band_n=self.Bands.load_WF(ik=n)
        band_m=self.Bands.load_WF(ik=m)
        if band_n[1].shape[0] >= band_m[1].shape[0]:
            nG = band_m[1].shape[0]
        else:
            nG = band_n[1].shape[0]
        return np.sum(np.abs(matvec(band_m[0][:][:nG],band_n[0][0][:nG]))**2, axis=1)




        

tr_mat = np.diag([2,2,1])
tr_mat = [[19,8,0],[-1,3,0],[0,0,1]]
klist_pc = np.loadtxt('kpt_pc.txt',dtype=float)
klist_pc = [[0,0.5,0],[1/3,1/3,0]]
test = Unfold(prefix='g_nc',tr_mat=tr_mat,klist_pc=klist_pc,band_ordered=False)
pass
# print(test.Bands.load_energy(10))
# print(test.Compute_Spectral_k(klist_pc[10],ik=1))

# # k-path: L-G-X-U,K-G. If the segmant is skipped, put a None between nodes.
# PC_BZ_path = [[0,-1/2,0], [0,0,0],[1/3,-2/3,0]] 
# # Number of k-points in each path segments. or, one single number if they are same.
# npoints_per_path_seg = (10,10) 
# # Labels of special k-points: list or string. e.g ['L','G','X','U','K','G'] or 'LGXUKG'
# special_k_points = "MGK"


# weight, mill = np.sum(np.real(np.multiply(WF,WF.conjugate())),axis=1)


# kpt_pc = np.loadtxt('kpt_pc.txt',dtype='float')
# kpt = 2 * kpt_pc


# kpt = kpt % 1.0
# K,map = np.unique(kpt,axis=0,return_inverse=True)

# print(kpt)
# print()
# print(map)

