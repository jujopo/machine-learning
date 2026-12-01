import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tools.plotting.decision_regions import decision_regions

iris = datasets.load_iris()
X = iris.data[:, [2, 3]]
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y
)

sc = StandardScaler()
sc.fit(X_train)
X_train_std = sc.transform(X_train)
X_test_std = sc.transform(X_test)

X_combined_std = np.vstack((X_train_std, X_test_std))
y_combined = np.hstack((y_train, y_test))

np.random.seed(1)
X_xor = np.random.randn(200, 2)
y_xor = np.logical_xor(X_xor[:, 0] > 0,
                       X_xor[:, 1] > 0)
y_xor = np.where(y_xor, 1, 0)
plt.scatter(X_xor[y_xor == 1, 0],
            X_xor[y_xor == 1, 1],
            c='royalblue',
            marker='s',
            label='Class 1',
            )
plt.scatter(X_xor[y_xor == 0, 0],
            X_xor[y_xor == 0, 1],
            c='tomato',
            marker='o',
            label='Class 0',
            )
plt.xlim((-3, 3))
plt.ylim((-3, 3))
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend(loc='best')
plt.tight_layout()
plt.show()

# Applying the kernel trick to separate the XOR data.
svm = SVC(kernel='rbf', random_state=1, gamma=0.1, C=10)
svm.fit(X_xor, y_xor)
decision_regions(X_xor, y_xor, classifier=svm)
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

# Kernel methods for finding separating hyperplanes in non-linear data

# Let's see the influence of the parameter gamma and how this affects
# the decision boundary. (larger gammas increase the influence/reach of
# the training examples, which leads to tighter and bumpier decision 
# boundaries)
gamma = 0.2
svm = SVC(kernel='rbf', random_state=1, gamma=gamma, C=1.0)
svm.fit(X_train_std, y_train)

decision_regions(X_combined_std,
                 y_combined, classifier=svm,
                 test_idx=range(105, 150))
plt.xlabel('Petal length [standardized]')
plt.ylabel('Petal width [standardized]')
plt.title(f'Decision boundaries for γ={gamma}')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

# Now for a different value of gamma. 
gamma = 100
svm = SVC(kernel='rbf', random_state=1, gamma=gamma, C=1.0)
svm.fit(X_train_std, y_train)

decision_regions(X_combined_std,
                 y_combined, classifier=svm,
                 test_idx=range(105, 150))
plt.xlabel('Petal length [standardized]')
plt.ylabel('Petal width [standardized]')
plt.title(f'Decision boundaries for γ={gamma}')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()