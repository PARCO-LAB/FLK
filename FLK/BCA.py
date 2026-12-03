from .utils import *


class Node():
    def __init__(self,name,pos):
        self.name = name
        self.pos = pos


class Link():
    """Bone length = mean of all the measured lengths, fixed once more than 5 samples have std < 5 cm.
    Mean and std are running (Welford), so memory and time per frame stay constant; `lengths` only keeps
    the last sample (read by BCA.correct). NaN samples (missing joints) are skipped: with np.mean/np.std over
    all lengths a single one made the length NaN and disabled the constraint on that bone for good."""
    def __init__(self,name,from_kp,to_kp,type="fixed"):
        self.name = name
        self.from_kp = from_kp
        self.to_kp = to_kp
        self.reset()

    def reset(self):
        self.lengths = []
        self.length = None
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def append(self,l):
        self.lengths = [l]
        if not np.isfinite(l):
            return
        self.n += 1
        delta = l - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (l - self.mean)
        # At least 5 samples with a variance less than 5 cm
        if self.length or ( self.n > 5 and np.sqrt(max(self.m2, 0.0) / self.n) < 0.05 ):
            self.length = self.mean

class DAG():
    num_dimension: int
    def compute_distance(self,a,b):
        # return np.sqrt( np.power(a[0]-b[0],2)+np.power(a[1]-b[1],2)+np.power(a[2]-b[2],2) )
        return np.sqrt( sum([np.power(a[i]-b[i],2) for i in range(self.num_dimension)]) )

    def __init__(self, skeleton, keypoints, num_dimension):
        self.num_dimension = num_dimension
        
        # For each keypoint create a node ad set the initial position
        self.joints = [ Node(keypoints[i],skeleton[num_dimension*i:num_dimension*i+num_dimension]) for i in range(len(keypoints))]

        self.bones = []
        self.bones.append(Link("RHumerus","RShoulder","RElbow"))
        self.bones.append(Link("RForearm","RElbow","RWrist"))
        self.bones.append(Link("LHumerus","LShoulder","LElbow"))
        self.bones.append(Link("LForearm","LElbow","LWrist"))
        self.bones.append(Link("RFemur"  ,"RHip","RKnee"))
        self.bones.append(Link("RTibia"  ,"RKnee","RAnkle"))
        self.bones.append(Link("RFoot"   ,"RAnkle","RFoot"))
        self.bones.append(Link("LFemur"  ,"LHip","LKnee"))
        self.bones.append(Link("LTibia"  ,"LKnee","LAnkle"))
        self.bones.append(Link("LFoot"   ,"LAnkle","LFoot"))

        self.update_bone_length(skeleton,keypoints)

    def reset(self):
        for b in self.bones:
            b.reset()

    def update_bone_length(self,s,names):
        for b in self.bones:
            try:
                i1 = [idx for idx, l in enumerate(names) if b.from_kp in l][0]
                i2 = [idx for idx, l in enumerate(names) if b.to_kp in l][0]
                b.append(self.compute_distance(s[self.num_dimension*i1:self.num_dimension*i1+self.num_dimension],s[self.num_dimension*i2:self.num_dimension*i2+self.num_dimension]))
            except:
                pass
    


class BCA():
    num_dimension: int
    def __init__(self,skeleton, keypoints, num_dimension):
        self.DAG = DAG(skeleton,keypoints, num_dimension)
        self.epsilon = 0.01 # bone-length error treshold
        self.num_dimension = num_dimension
        
    def reset(self):
        self.DAG.reset()

    def correct(self,s,names):
        # Update with the current measurement
        self.DAG.update_bone_length(s,names)
        
        # Check if there is anything to correct
        for b in self.DAG.bones:
            if b.length and abs(b.length - b.lengths[-1])/b.length > self.epsilon:
                a_i = names.index(b.from_kp)
                b_i = names.index(b.to_kp)
                A = s[self.num_dimension*a_i:self.num_dimension*a_i+self.num_dimension]
                B = s[self.num_dimension*b_i:self.num_dimension*b_i+self.num_dimension]
                s[self.num_dimension*b_i:self.num_dimension*b_i+self.num_dimension] = b.length * (B-A) / np.linalg.norm(B-A) + A
        
        return s           
