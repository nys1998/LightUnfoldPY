import numpy as np
import matplotlib.pyplot as plt
import re

class BandStructure():
    def __init__(self,filename:str):
        self.projection = None
        self.nbnd,self.nks,self.klist,self.e = self.load_band(filename)
        self.jump = []
        self.high_sym,self.sym = self.load_rap(filename)
        self.find_kink_jump()

    def load_band(self,filename):
        with open(filename,'r') as f:
            line = f.readline().split()
            nbnd = int(line[2].strip(','))
            nks = int(line[4])
            klist = []
            e = np.zeros((nbnd,nks))

            for k in range(nks):
                line = f.readline() 
                if line == '':
                    break
                klist.append([float(m) for m in line.split()])

                n = 0
                while n < nbnd:
                    line = f.readline().split()
                    for m in line:
                        e[n,k] = float(m)
                        n += 1
        return nbnd,nks,np.array(klist),e

    def load_rap(self,filename):
        try:
            with open(f'{filename}.rap','r') as f:
                line = f.readline().split()
                nbnd = int(line[2].strip(','))
                nks = int(line[4])
                assert (nbnd == self.nbnd and nks == self.nks), "rap file doesn't belong to the same calculation"
                klist = []
                high_symmetry = []
                sym = np.zeros((nbnd,nks))

                for k in range(nks):
                    line = f.readline().split()
                    if line == '':
                        break
                    klist.append([float(m) for m in line[:3]])
                    high_symmetry.append(line[3] == 'T')

                    n = 0
                    while n < nbnd:
                        line = f.readline().split()
                        for m in line:
                            sym[n,k] = int(m)
                            n += 1
            return high_symmetry,sym
        except:
            return np.ones(self.e.shape) == False,None

    def load_projection(self,projection:BandProjection, mul:int = 1):
        projs = projection.projections
        spin = False
        if projs == None:
            raise ValueError('No projection chosen!')
        if projs[0][1][0].shape[1] != self.nks:
            if projs[0][1][0].shape[1] == self.nks * 2:
                spin = True
            else:
                raise ValueError('Projection doesnt match band structure')

        weight = projs[0][0]*np.copy(projs[0][1][0])
        for i in range(len(projs)):
            weight = weight + projs[i][0]*np.copy(projs[i][1][0])

        if spin == True:
            temp = weight[:,:self.nks]
            temp += mul * weight[:,self.nks:]
        weight = np.copy(temp)
        self.projection = weight

    def get_path(self):
        k = []
        klist = self.klist
        for n in range(len(klist)):
            if n == 0:
                k.append(0)
                continue

            if n in self.jump:
                k.append(klist[n-1])

            k.append(k[n-1] + np.linalg.norm(klist[n]-klist[n-1]))
        return np.array(k)       

    def find_kink_jump(self):
        k_gap = np.linalg.norm(self.klist[1] - self.klist[0])
        for n in range(1,len(self.klist)):
            k1 = self.klist[n-1]
            k2 = self.klist[n]
            length = np.linalg.norm(k2-k1)
            if  length > 10 * k_gap:
                self.high_sym[n] = True
                self.jump.append(n)
            if np.isclose(np.dot(k2,k1)/length,1):
                self.high_sym[n] = True

    def symmetry_matching(self,weight=None):
        for n in range(len(self.klist)-1):
            
            temp = np.copy(self.sym[:,n+1])
            ind = []
            for i in range(self.nbnd):
                if n == 10 and i == 19:
                    pass
                match = np.where(temp==self.sym[i,n])[0] # symmetry-matching
                if len(match) == 0 or self.high_sym[n] or self.high_sym[n+1]:
                    candidates = np.where(temp != -9)[0]
                    match = candidates[np.argmin(np.abs(self.e[candidates, n+1] - self.e[i, n]))]
                else:
                    distance = np.abs(self.e[match,n+1]-self.e[i,n])

                    if np.min(distance) < 0.2:
                        match = match[np.argmin(distance)]
                    else:
                        candidates = np.where(temp != -9)[0]
                        match = candidates[np.argmin(np.abs(self.e[candidates, n+1] - self.e[i, n]))]
                if np.abs(self.e[match,n+1]-self.e[i,n]) > 0.3:
                    pass
                temp[match] = -9
                ind.append(match)
            self.e[:,n+1] = self.e[ind,n+1]
            self.sym[:,n+1] = self.sym[ind,n+1]
            if weight is not None:
                weight[:,n+1] = weight[ind,n+1]   
    
    def plot(self,fermi,HSP_Txt=[],gapped=False,dpi=150,show=False,**plotargs):
        k = self.get_path()

        # Calculate VBM (as fermi) and band gap if it is gapped
        if gapped == True:
            fermi = np.max(self.e[self.e - fermi < 0])     
            CBM = np.min(self.e[self.e - fermi > 0])     
            print(f'Band gap is {CBM-fermi:.2f} eV')

        plt.figure(dpi=dpi)

        if self.projection is not None:
            self.symmetry_matching(weight=self.projection)
            for n in range(self.nbnd):
                plt.scatter(k,self.e[n,:]-fermi,c=self.projection[n,:],marker='o', **plotargs)
            plt.colorbar()
            
        else:
            self.symmetry_matching()
            for n in range(self.nbnd):
                plt.plot(k,self.e[n,:]-fermi,marker='o',ms=1,lw=1,c='b')

        for h in k[self.high_sym]:
            plt.axvline(h,c ='k')
        if len(HSP_Txt) != len(self.high_sym):
            plt.xticks(k[self.high_sym],HSP_Txt)
        plt.axhline(0,c='k',ls='dashed',lw=1)
        plt.xlim(k[0],k[-1])
        plt.ylim(-8,8)
        plt.ylabel('Energy (eV)',fontsize=12)
        if show == True:
            plt.show()
        else:
            plt.savefig('band.png')

class BandProjection():
    def __init__(self,fname):
        self.fname = fname
        self.states = self.load_file()
        self.projections = []
        pass

    def __sub__(self, other):
        pass

    @staticmethod
    def clean_text(str,char='(),='):
        for c in char:
            str=str.replace(c,' ')
        return str
    
    def load_file(self):
        with open(self.fname,'r') as f:
            data = f.read()
            indices = ([m.start() for m in re.finditer('state #', data)])
            diff = indices[1]-indices[0]
            states = []
            for i in indices:
                newline_pos = data[i:].find('\n')
                text=self.clean_text(data[i:i+newline_pos]).split()
                dict = {}
                dict['atom']=int(text[4])
                dict['elem']=text[5]
                for j in range(6,len(text),2):
                    dict[text[j]] = float(text[j+1])
                states.append(dict)
        return states

    def load_weight(self,filtered,return_k=False):
        fname = self.fname
        orbital_list = filtered
        ids_pattern = "|".join(map(str, orbital_list)) 

        pattern = r"(\d*\.?\d+)\s*\*\s*\[#\s*(" + ids_pattern + r")\]"
        with open(fname) as f:
            f = f.read()
            k_ind = [m.start() for m in re.finditer(r"k =", f)]
            k_list = []
            energy_arr = []
            coeff_arr = []
            for n in range(len(k_ind)):
                if n < len(k_ind)-1:
                    e_ind = np.array([m.start() for m in re.finditer(r"====", f[k_ind[n]:k_ind[n+1]])])+ k_ind[n]
                else:
                    e_ind = np.array([m.start() for m in re.finditer(r"====", f[k_ind[n]:])]) + k_ind[n]
                k_list.append(f[k_ind[n]+3:e_ind[0]].split())
                energy = []
                coeff_tmp = []
                for j in range(int(len(e_ind)/2)):
                    energy.append(float((f[e_ind[2*j]:e_ind[2*j+1]].split()[4])))

                    if 2*j + 1 < len(e_ind) - 1:
                        slice = f[e_ind[2*j+1]:e_ind[2*j+2]] 
                    else: 
                        try:
                            slice = f[e_ind[2*j+1]:k_ind[n+1]] 
                        except:
                            slice = f[e_ind[2*j+1]:] 

                    coeff = 0
                    for match in re.finditer(pattern, slice):
                        coeff += float(match.group(1))
                        # id_num = match.group(2)
                        # start_pos = match.start()
                    coeff_tmp.append(coeff)
                coeff_arr.append(coeff_tmp)
                energy_arr.append(energy)

        if return_k == True:
            k_list=np.array(k_list,dtype=float)
            k = np.zeros(k_list.shape[0])
            kdiff = np.sqrt(np.sum(np.square(np.diff(k_list,axis=0)),axis=1))
            for i in range(k_list.shape[0]-1):
                k[i+1] = k[i] + kdiff[i]
            return k,np.array(coeff_arr,dtype=float).T,np.array(energy_arr,dtype=float).T

        return np.array(coeff_arr,dtype=float).T,np.array(energy_arr,dtype=float).T

    def select_projection(self,return_k=False,**kwargs):
        valid_param = ['atom','elem','l','m','j','m_j']

        arr = [[m for m in range(len(self.states))]]
        filter = []
        weight = 1
        for key,value in kwargs.items():
            if key == 'weight':
                weight = value
                continue
            assert key in valid_param, 'Found invalid parameter(s)'
            temp = []
            filter.append(value)
            for s in self.states:
                try:
                    temp.append(s[key])
                except:
                    raise KeyError(f'{key} not found in the projection data')
            arr.append(temp)
        arr = np.array(arr).T
        for i in range(len(filter)):
            try:
                arr = arr[np.array(arr[:,i+1],dtype=float) == filter[i]]
            except:
                arr = arr[arr[:,i+1] == filter[i]]

        if return_k == True:
            return self.load_weight(np.array(arr[:,0],dtype=int),return_k=True)
            
        self.projections.append((weight,self.load_weight(np.array(arr[:,0],
                                                                        dtype=int))))
        
                
# band = BandStructure('3.2_bands.dat')

dos = BandProjection('kpdos.out')
k,coeff,E=dos.select_projection(True,elem='Se',l=1,weight=1)
np.savetxt('k',k)
np.savetxt('coeff',coeff)
np.savetxt('E',E)
pass
# dos.select_projection(elem='O',l=1,weight=-1)
# band.load_projection(dos)
# band.plot(fermi=13,gapped=True,HSP_Txt=['F',r'$\Gamma$','T','K','L','$\Gamma$'],show=True,s=10)
