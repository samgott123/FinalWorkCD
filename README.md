## Execution Overview

The experimental workflow is divided into four main scripts:

- **Clustering**:  
  In this script, the clustering process is executed, producing the label values that define the partition \( P \). These labels indicate the cluster assignment for each data point and are used to organize the subsequent training process.

- **Baseline (Sequential Execution)**:  
  In this script, the proposed subset modeling strategy is executed in a sequential manner. Each cluster model is trained one after another, without parallelization, serving as a reference for performance and execution time.

- **Workflow (Parallel Execution)**:  
  In this script, the same subset modeling strategy is implemented using a parallel approach. Leveraging Parsl, the training of cluster models is executed concurrently, improving computational efficiency.

- **Global Model**:  
  In this script, a single global model is trained using the entire dataset. This model serves as a baseline for comparison against the cluster-based models in terms of predictive performance.
