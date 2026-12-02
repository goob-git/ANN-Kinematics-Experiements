# ANN-Kinematics-Experiements
Constrasting the traditional Inverse Kinematics world, with ANN-based approaches. 
The aim of this research study is to compare the efficiency, scalability and performance of geometric kinematic solving algorithms as opposed to deep learning, ANN driven approximation models for selected forward/inverse kinematics problems in a real-world environment.
The algorithm’s efficiency will be measured and contrasted by analysing and comparing the hardware resources they utilise while performing their function. These hardware resources include metrics such at RAM utilization, CPU utilization and GPU compute used to perform calculations.
Other performance factors such as how common kinematics issues are managed, execution latency and positional prediction accuracy will also be documented and compared where possible on a case-by-case basis. 

This study is conducted to broaden knowledge base to the currently fast-developing field of robotics and AI. The trade-off between traditional hard-coded solvers and novel O(1) neural algorithms is currently under-explored in this field. This study provides more insight into this topic. 

Algorithm 1: Forward Kinematics. 
This algorithm creates random joint angles within specified tolerances, then solves them to create a list of random x, y, z, pitch and joint angle combinations. This is then stored in an Excel file. 

Algorithm 2: Inverse Kinematic Geometric Solver. 
This algorithm reads the Excel file created by the first algorithm, then solves it iteratively to find it's own Inverse Kinematics solutions for the joint angles corresponding to x,y,z position. It stores its solutions as a second sheet. 

Algorithm 3: ANN Inverse Kinematic Solver. 
This algorithm trains a regressor to solve the Inverse Kinematics created by the generation algorithm. It trains off the same spreadsheet, then creates another sheet storing its solutions. 

Algorithm 4: Plotting 
It just takes the joint angles provided by the two solution algorithms and converts them into a 3-D plot of the robotic arm position, this was done as a failsafe if our physical robotic arm did not work (group research project). 

You are welcome to read through the mini dissertation if you want experimental results and further insights into how the algorithms work :)
