RESOURCES USED
Goal: be able to explain how this works in my own words
1. Watch the 3Blue1Brown "Neural networks" playlist, chapters 1 to 4 (what a neural network is, gradient descent, backpropagation). About 1 hour. Pause and take notes.
CHAPTER-1
>>So, the basic idea is breaking it into various layers wherein
>>Each neuron at its core just holds a number(in the given example 28*28 pixels = 784 neurons),later he said its a function taking in inputs and throwing an output
>>The greyscale number of each neuron in the particular example is called its "activation",
>>ranging from 0.1 for black to 1.0 for white
>>layering:
-First layer has 784 neurons
-Hidden lauyering
-Activation in 1 layer brings activation in the next layers
-May have several hidden layers(arbitrarily)
-in the last layer(for this example)the greyscale of each neuron(numbere 0-9) corresponds to how much the network 
__thinks which number has been inputted
>>Breaking down how 9 is read the system will break it down into o and l and then break o into various sections of the circles and so on.
>>Parameters:
  what dials and knobs must i be able to tweak so that it is expressive to enough to capture the patter in question.
>>We assign weight to each connection between a neuron in the second layer and  the neurons in the first layer.
>>So, since the number of weights = no of pixels or neurons in the first layer he likes to think of them as a corresponding matrix wherein a11 is the weight of the neuron at 11 position and so on.
>>so w1a1+ w2a2........+wnan but notice sice we are on a greyscale the output of this has to be squished between 0 and 1 so take the sigmoid function 1/(1+e^-x) notice how this function is between 0 and 1 for all real numbers wherin very negative inputs endup very close to zero and very positive very close to 1. ill use the symbol ^ to depeict sigmoid from hereon out.
>>activation is just a measure of how positive the relative weighted sum is ^(w1a1+w2a2+w3a3+......+wnan)
>>but you may change this by adding a bias maybe the neuron is only active when the weighted sum is >10 so you add a bias. in this case ^(w1a1+w2a2+.....+wnan-10).
>>so every neuron in the second layer has a weight corresponding to each neuron in the first layer + a bias corresponding to each neuron in the second layer.
>>Parameters=Total weights+Total biases.{here our limit is 350,000}
>> for examples the given netwrok with 784,16,16,10 layer connctions has 784*16+16*16+16*10 + 16 +16+10 parameters
>>This can be represented as matrix multiplication where the weights corresponding to each neuron in the next layer form a row with exactly as many coplumns as the number of elements in the first layer. if there are n neurons in the first layer and k in the second this is a k*n matrix which is multiplied a column matrix containing the corresponding activation + a bias vector and then sigmoid of this thing.

...NOTE:Sigmoid is ld school we now use ReLU:rectified linear unit+ max(0,a)
CHAPTER-2:GRADIENT DECESNT(After CNN Notes)
>So, Conceptually our idea is minimizing the error function:Machine learning
>We intialize all the weights and biases randomly.
>Define cost function:Add up the square of difference for this particular example
>you then calculate the average cost over your dataset. the higher this cost the messier your network is.
>>Now we see how gradient descent comes into the picture my goal is to minimize this cost function.
>>At any point find slope shift left if positive right if negative.>>You approach a local minima.It's difficult however to arrive at the global minima.
>Notice,How if your steps are proportiional to the slope the steps get smaller as the slope flattens
>>THE GRADIENT OF A FUNCTION GIVES YOU THE DIRECTION OF STEEPEST ASCENT
>>-ve of this gives the direction of steepest descent.
>>Compute GradC take a small step in -GradC and repeat
>>You want this cost function to be smooth thats why the outputs of neurons is continous not bit on or bit off.
>>It'll give nonsense answers because it's a contrained training set because it's universe is just the training data
THIS IS OLD TECH MULTILAYER PERCEPTRON
HE RECOMMENDS MIECHAEL NIELSON'S BOOK

>>>>>>>>>>>BackPropagation
>Algo for calculating Gradient
>The magnitude of each component tells you how sensetive each weight and bias is to changes.
>INTUITIVE UNDERSTANDING:
>>tO increase the activation in any layer you can
1.Increase the bias
2.increase the weights(in proportion of ai)
>>"Neurons that fire together wire together":Hebian Theory of biological neurons.
>>Neurons which we wish to become most active and the ones that are most active get strongly linked.
3.increase the activations in the previous layers(proportional to wi)

>You give a list of nudges that you want to happen to second to lasy layer and then recursevily to all previous layers.
<Stochastic Gradient Decesnt>
>>you shuffle your training datat into small mini batches and calculate the gradient descent in each step.

>>What RELATIVE proportion to the changes made cause the most rapid decrease uin the cost function?????
>>True Gradient descent would involve doing this for each row and averaging.But thats slow
>>you randomly divide the datat into mini batches and this causes a converagence at a local minima



CALCULUS FOR BACKPROPAGATION...........
too complicated to type - I'm writing this i my notebook.

2. Read the Stanford CS231n notes page "Convolutional Neural Networks" (cs231n.github.io/convolutional-networks). Focus on the conv layer, parameter sharing, pooling and the output-size formula. Skip the case studies.
>>>INSTEAD I USED AISHWARAYA MA'AM'S NOTES
>>>>>>AISHWARAYA MA'MAM's NOTES(after 3B1B lec-1)
1.CNN(Convolutional Neural Networks)
>>Benefits
•
Spatial structure preserved
•
Reduces parameters
•
Captures local patterns like edges and corners
>>Image=Height*Width*Channels
>>>>LOCAL RECEPTIVE FIELD
>>1.your local receptive field is called the kernel(F)//Filter is your matrix of learnable weights used to detect features
>>2.Stride is number of pixels (or steps) by which the kernel (filter) shifts across the input matrix during a convolution operation.9 (S)
>>3.Padding is essentially the border region(P)
>>all these three terms are different for width and height

>>Output sizew=(Nw-Fw+2Pw)/Sw +1 and similarily for height
>>feature map= OSh*OSh.

>>>>WEIGHT SHARING
>>Huge reduction in parameters
>>The same filter (kernel weights) is applied across the entire image.

>>>>FEATURE EXTRACTION
>>Early Layer Features    >>Middle Layers Extract       >>Deep Layers Extract   
•Edges                     •Corners                       •Objects
•Gradients                 •Curves
•Lines                     •Textures

>>>>HIERARCHICHAL LEARNING
>>CNN learns in layers of abstraction, What this means is:Each layer learns features from previous layer’s output
>>Layer-wise Representation:
Layer 1:
Low-level features (eg. edges)
Layer 2:
Combine edges → corners
Layer 3:
Combine corners → shapes
Layer 4:
Combine shapes → object parts
Deep layers:
Whole object

>>>CNN ARCHITECTURE
Feature Extraction:>>Input Layer>>>Convolution and Pooling repeated N times
Classification:>>Fully connected Dense Layers>>Output Layers

>>>CONVOLUTION>>>
•
Mathematical operation used to detect patterns such as edges, textures and shapes in images.
•
Key feature:
1) Linear – Each output value is computed as a weighted sum of neighboring pixels.
2) Shift Invariant – Same filter (kernel) is applied across the entire image

•
Kernel Size: The kernel size defines the field of view of the
convolution. A common choice for 2D is 3 — that is 3x3
pixels.
•
Stride: The stride defines the step size of the kernel when
traversing the image.
•
Padding: Adding extra pixels (usually zeros) around the input image
to control output size.
a) Better handling of border pixels.
b) Prevents size shrinkage.

>>At its core it reduces a large matrix into a smaller one each neuron or element of which represents a convolved feature value

•
One filter→One feature map
•
K filter→K feature maps
•
Output depth = Number of filters


>>>>POOLING<<<<
>>Downsampling operation that reduces spatial dimensions of feature maps retaining the most important information.
>>Operates on small regions of feature map and replaces them with a single representative value
>>Translation Invariance – Model becomes less sensitive to small shifts in image.
>>No Learnable Parameters

O=floor((N-F)/2)+1

>>Max Pooling                                        >>Average Pooling
-Selects the maximum value from Pooling window.      -Computes average of value in the window
-Commonly used                                       -less widespread

>>Advantages
• Reduces feature map size
• Reduces computation
• Makes model robust to small shifts
• Help prevent overfitting

____Classification____
>>Flatten Layer: Reshapes the 2D feature maps into a long 1D input vector.   
>>Fully Connected Layer (Standard ANN): Takes the vector and processes it using standard neural network weights (z = wx + b).   
>>Softmax Output: Converts the final scores into a multi-class probability distribution.  
>> Loss & Backpropagation: Computes the error and updates the filters and weights across the network.  


<<<<<GRADIENT DESCENT>>>>>
WAY TOO MATHEMATICAL-SKIPING
<<<<<<BackPropagation>>>>>>
>>Forward Pass
>>Loss Computation(using MSE or Cross Entropy)
>>Backward Pass
>>Weight Update
>>Repeat until convergence

(WAYYYYYYY TOOO MATHEMATICAL)
Shortcomings:
1. Vanishing Gradient Problem:
>Gradients become extremely small in deep networks
>Early Layers stop learning.
>Common with sigmoid and tanh.

2. Sensetivity to intial weight
>leads to poor or failed convergence
>zero or improper leads to broken learning.
(She reccomends Xavier or He intialization but i don't understand much of it.)

3. Exploding gradient
>Causes unstable training and divergence
(Is this why i called optimizer.zero_grad() before every batch) 

4. Local minima and Saddle points
>Training slowes down on non convex error surface 


<<<<<<<LeNet>>>>>>>
WILL DO LATER I THINK IS LARGELY IRRELEVANT
<<<<<<<AlexNet>>>>>>>
SAME LATER


3. Do the official PyTorch tutorial "Learn the Basics" on pytorch.org/tutorials (Tensors, Datasets and DataLoaders, Build the Model, Autograd, Optimization). Type along instead of just reading.
>>>
4. Open train_template.py and write a comment in your own words above every line you can. Lines you cannot explain are your question list.
5. Optional but very useful: 3Blue1Brown "But what is a convolution?" and Andrej Karpathy's "micrograd" video (backpropagation from scratch).

QUESTIONS FOR UNDERSTANDING
1. What is a tensor? What is the shape of one batch of our images?
>A tensor is nothing but a bunch of matrices stacked on top of each other each having the same dimensions.
>96*96*3
2. What does a single neuron compute?
>A single neuron is a function at it's core accepts a value and spits out another// more simply it's just a number.
3. Why do we need a nonlinearity like ReLU between layers?
>>ReLU ore Rectified Linear Unit Preserves the idea of a sigmoid but it splits the training into two linear branches (it is easy to train models on linear functions). ReLU=max(0,a)
4. What does a 3x3 convolution layer with 32 filters do to an image with 3 channels? How many parameters does it have?
>>
5. What do stride and padding do? Use the formula out = floor((in + 2*padding - kernel) / stride) + 1. Check it: in=96, kernel 3, padding 1, stride 2 gives 48.
>>Formally,Stride is the number of pixels a CNN jumps during convolution. YES, Verified.
6. What does BatchNorm do, and why does a model behave differently in train() and eval() mode?
>>Batch Norm "normalizes" these values (forces them to have a mean of 0 and a variance of 1) this is similar to what we do in normal ML Normalisation yk x-xmin/xmin-xmax and so on.
BatchNorm learns two trainable parameters per channel:   
Scale (alpha): Stretches the range back out.
Shift (beta): Shifts the mean back.(this makes biases redundant)
>>train() uses like dynamic sliding average.
>>eval() uses yk like a frozen value learned during the trainig.
7. Why end with global average pooling plus one Linear layer instead of flattening everything into a big Linear layer?
>>How i understand it is that the latter willl require a lot of parameters while GAP will just take the average of your W and H and shirnk them down to 1*1
8. What does softmax output? What does cross-entropy loss measure? What does label smoothing change?
>>raw, unconstrained model scores (called logits) and squishes them into probabilities between 0 and 1 that add up to 100%;; remember the formula involving exponents in aishwaraya ma'ams notes.
>>Cross Entropy measures how wrong those predicted probabilities are compared to the true label
>>Remember how in 3B1B he mentions inestaed of beig bit on or bit off the greyscale is contionous because you want your root mean squared cost function to be smooth.
9. What is a gradient? What is the learning rate? Explain backpropagation in one paragraph.
>>Gradient in essence is the partial derivative of the function in terms of all the varaibles involved.At any point it tells us the direction of steepest ascent(and similairly desecent).
>>Backpropagation is just like you start up atthe final layer know that there is an issue and go back one hidden layer at a time to see where the error lies.
10. How do Adam and AdamW differ from plain gradient descent, and what is weight decay for?
>>
11. Define epoch, batch, step. Why vary the learning rate during training (warmup then decay)?
>>Epoch: One complete pass of the model through your entire training dataset.
>>Batch: A small chunk of data (e.g., 32 images) processed together at once.
>>Step: A single update of the model's weights after processing one batch.
>>Warm-up: Start with a tiny learning rate so the model doesn't violently break pre-trained weights early on.
>>Decay: Lower the learning rate near the end of training so the model can take smaller, precise steps to settle gently into the best minimum without bouncing past it.
12. What are overfitting and underfitting? How do you recognise each from training and validation accuracy?
>>Underfitting is when the model is simply naive so both the training and the evaluation scores are bad
>>>Overfitting is when the model memorises the training data so good score on training bad on evaluation
13. Why do we keep a validation set, and why must the hidden test set never influence your decisions?
>>Validation set is like a report card, to check model progress
>>Because you make models for real world deployement and you do not know what kind of data the real world will throw at it.
14. Why does data augmentation help when you have only about 900 images?
>>To prevent memorizations
15. What is a depthwise convolution versus a pointwise (1x1) convolution, and why is the pair much cheaper than one normal 3x3 convolution?
>>Depthwise Convolution: Applies a separate 3*3 filter to each channel independently (it filters spatial patterns without mixing the color channels together).
>>Pointwise Convolution: Uses a 1*1 convolution to blend all those channels together.
>>Why it's cheaper: Doing it in these two separate steps cuts down the math (floating-point operations) and parameters by roughly 8 to 9 times compared to a standard 3x3 convolution, giving you nearly the same accuracy at a fraction of the computational cost.
16. What is dropout?How is it useful?
Dropout is like a random blackout drill for your neural network. During training, it randomly deactivates a percentage of neurons (like 20% in your nn.Dropout(0.2) layer).
 It forces the network not to rely too heavily on any single neuron or pathway, preventing memorization and forcing it to learn robust, distributed features. During evaluation (model.eval()), dropout is automatically turned off so all neurons are active.



Parameter-counting worksheet (do it by hand): (a) conv 3 to 32 channels, 3x3, no bias; (b) BatchNorm on 32 channels (2 per channel); (c) depthwise 3x3 on 64 channels, no bias; (d) pointwise 64 to 128, no bias; (e) Linear 256 to 6 with bias. Check: 864, 64, 576, 8,192 and 1,542.


What you actually do. Work out five small calculations on paper or a calculator, and write each one in docs/concepts.md as “formula, then the numbers, then the answer”. No code is needed.

A normal convolution layer has kernel height × kernel width × input channels × output channels parameters. A layer with 32 output channels is 32 filters, and each filter is a small box of numbers that looks at a 3×3 patch across all the input channels. Item (a): 3 to 32 channels, 3x3, no bias. Each filter has 3 × 3 × 3 = 27 numbers, and there are 32 filters, so 27 × 32 = 864.
BatchNorm has 2 parameters per channel (a scale and a shift that it learns). Item (b): 32 channels gives 2 × 32 = 64.
A depthwise convolution gives each channel its own single 3×3 filter, with no mixing between channels. That is 3 × 3 × channels. Item (c): 64 channels gives 3 × 3 × 64 = 576.
A pointwise convolution is a 1×1 convolution, so it has input channels × output channels parameters. Item (d): 64 to 128 gives 64 × 128 = 8,192.
A Linear layer has inputs × outputs + outputs parameters. The extra term is one bias number per output. Item (e): 256 to 6 gives 256 × 6 + 6 = 1,536 + 6 = 1,542.

Do each one on your own first, then compare with the bold numbers. If you want a calculator, type py -c "print(3*3*3*32)" in the terminal.

Why these five. They are exactly the pieces the model in Part 4 is built from: item (a) is the stem, (b) is every BatchNorm, (c) and (d) together make a depthwise-separable block, and (e) is the final layer.

A final check: a DSBlock from 64 to 128 channels adds up to 9 × 64 + 2 × 64 + 64 × 128 + 2 × 128. Calculate that. You should get 576 + 128 + 8,192 + 256 = 9,152, which is one row of the table in Part 4. If you get it, you understand the budget and can check any layer you design.



