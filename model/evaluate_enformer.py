from tqdm import tqdm
import tensorflow as tf
import torch
import numpy as np
import pickle

def _reduced_shape(shape, axis):
  if axis is None:
      return tf.TensorShape([])
  return tf.TensorShape([d for i, d in enumerate(shape) if i not in axis])


class CorrelationStats(tf.keras.metrics.Metric):
  """Contains shared code for PearsonR and R2."""

  def __init__(self, reduce_axis=None, name='pearsonr'):
    """Pearson correlation coefficient.

    Args:
      reduce_axis: Specifies over which axis to compute the correlation (say
        (0, 1). If not specified, it will compute the correlation across the
        whole tensor.
      name: Metric name.
    """

    super(CorrelationStats, self).__init__(name=name)
    self._reduce_axis = reduce_axis
    self._shape = None  # Specified in _initialize.


  def _initialize(self, input_shape):
    # Remaining dimensions after reducing over self._reduce_axis.
    self._shape = _reduced_shape(input_shape, self._reduce_axis)

    weight_kwargs = dict(shape=self._shape, initializer='zeros')
    self._count = self.add_weight(name='count', **weight_kwargs)
    self._product_sum = self.add_weight(name='product_sum', **weight_kwargs)

    self._true_sum = self.add_weight(name='true_sum', **weight_kwargs)
    
    self._true_squared_sum = self.add_weight(name='true_squared_sum',
                                             **weight_kwargs)
    self._pred_sum = self.add_weight(name='pred_sum', **weight_kwargs)
    self._pred_squared_sum = self.add_weight(name='pred_squared_sum',
                                             **weight_kwargs)
                                            

  def update_state(self, y_true, y_pred, sample_weight=None):
    """Update the metric state.

    Args:
      y_true: Multi-dimensional float tensor [batch, ...] containing the ground
        truth values.
      y_pred: float tensor with the same shape as y_true containing predicted
        values.
      sample_weight: 1D tensor aligned with y_true batch dimension specifying
        the weight of individual observations.
    """
    
    if self._shape is None:
      # Explicit initialization check.
      self._initialize(y_true.shape)
    #y_true.shape.assert_is_compatible_with(y_pred.shape)
    # print("y_true.shape", y_true.dtype)
    # print("y_pred.shape", y_pred.dtype)
    # print("y_true.shape", y_true)
    # print("y_pred.shape", y_pred)
    assert y_true.shape == y_pred.shape
    y_true = tf.cast(y_true, 'float32')
    y_pred = tf.cast(y_pred, 'float32')
    
    
    self._product_sum.assign_add(
        tf.reduce_sum(y_true * y_pred, axis=self._reduce_axis))
    if tf.math.reduce_any(tf.math.is_nan(self._product_sum))==True:
      print("self._product_sum.shape",self._product_sum.shape)
      print("is nan this", tf.math.reduce_any(tf.math.is_nan(self._product_sum)))
    
    self._true_sum.assign_add(
        tf.reduce_sum(y_true, axis=self._reduce_axis))
    if tf.math.reduce_any(tf.math.is_nan(self._true_sum))==True:
      print("self._true_sum.shape",self._true_sum.shape)
      print("is nan this", tf.math.reduce_any(tf.math.is_nan(self._true_sum)))
    
    self._true_squared_sum.assign_add(
        tf.reduce_sum(tf.math.square(y_true), axis=self._reduce_axis))
    if tf.math.reduce_any(tf.math.is_nan(self._true_squared_sum))==True:
      print("self._true_squared_sum.shape",self._true_squared_sum.shape)
      print("is nan this", tf.math.reduce_any(tf.math.is_nan(self._true_squared_sum)))

    self._pred_sum.assign_add(
        tf.reduce_sum(y_pred, axis=self._reduce_axis))
    #if tf.math.reduce_any(tf.math.is_nan(self._pred_sum))==True:
    # print("self._pred_sum.shape",self._pred_sum.shape)
    # print("self._pred_sum",self._pred_sum)
    #print("is nan this", tf.math.reduce_any(tf.math.is_nan(self._pred_sum)))

    self._pred_squared_sum.assign_add(
        tf.reduce_sum(tf.math.square(y_pred), axis=self._reduce_axis))
    if tf.math.reduce_any(tf.math.is_nan(self._pred_squared_sum))==True:
      print("self._pred_squared_sum.shape",self._pred_squared_sum.shape)
      print("is nan this", tf.math.reduce_any(tf.math.is_nan(self._pred_squared_sum)))

    self._count.assign_add(
        tf.reduce_sum(tf.ones_like(y_true), axis=self._reduce_axis))
    if tf.math.reduce_any(tf.math.is_nan(self._count))==True:
      print("self._count.shape",self._count.shape)
      print("is nan this", tf.math.reduce_any(tf.math.is_nan(self._count)))

    
  def result(self):
    raise NotImplementedError('Must be implemented in subclasses.')

  def reset_states(self):
    if self._shape is not None:
      tf.keras.backend.batch_set_value([(v, np.zeros(self._shape))
                                        for v in self.variables])


class PearsonR(CorrelationStats):
  """Pearson correlation coefficient
  Computed as:
  ((x - x_avg) * (y - y_avg) / sqrt(Var[x] * Var[y])
  """

  def __init__(self, NaNdir, reduce_axis=(0,), name='pearsonr'):
    """Pearson correlation coefficient.

    Args:
      reduce_axis: Specifies over which axis to compute the correlation.
      name: Metric name.
    """
    super(PearsonR, self).__init__(reduce_axis=reduce_axis,
                                   name=name)
    self.NaNdir = NaNdir
  def result(self):
    
    true_mean = self._true_sum / self._count
    pred_mean = self._pred_sum / self._count
    
    covariance = (self._product_sum
                  - true_mean * self._pred_sum
                  - pred_mean * self._true_sum
                  + self._count * true_mean * pred_mean)

    # true_var = self._true_squared_sum - self._count * tf.math.square(true_mean)
    # pred_var = self._pred_squared_sum - self._count * tf.math.square(pred_mean)
    true_var = self._true_squared_sum - self._count * (true_mean) * (true_mean)
    pred_var = self._pred_squared_sum - self._count * (pred_mean) * (pred_mean)
    #tp_var = tf.math.sqrt(true_var+0.0000000001) * tf.math.sqrt(pred_var+0.0000001)
    tp_var = tf.math.sqrt(true_var+0.00001 * self._count) * tf.math.sqrt(pred_var+0.00001 * self._count)
    # print("self._count", self._count)
    # correlation = covariance / (tp_var+0.00001 * self._count)
    correlation = covariance / (tp_var)

    is_neg_true_var= true_var<0
    is_neg_pred_var= pred_var<0
    
    sum_nan_covariance = tf.math.reduce_any(tf.math.is_nan(covariance))
    sum_nan_tp_var = tf.math.reduce_any(tf.math.is_nan(tp_var))
    sum_nan = tf.math.reduce_any(tf.math.is_nan(correlation))

    def find_index(matrix):
      (A,)= matrix.shape
      # print("A",A)
      count_NaN=0
      NaN_index=-1
      for a in range(0,A):
        if matrix[a]==True:
          count_NaN+=1
          NaN_index=a
          # print("count_NaN ", count_NaN)
          # print("NaN_index ", NaN_index)
      return NaN_index

    if sum_nan==True:
    
      print("")
      # print("")
      a= find_index(tf.math.is_nan(correlation))
      print("NaN index ",a)
      print("sum_nan_covariance", sum_nan_covariance)
      print("covariance[a]", )
      print("sum_nan_tp_var", sum_nan_tp_var)
      print("tf.math.is_nan(correlation)[a]",tf.math.is_nan(correlation)[a])
      print("tf.math.is_nan(tp_var)[a]",tf.math.is_nan(tp_var)[a])
      print("tf.math.is_nan(covariance)[a]",tf.math.is_nan(covariance)[a])
      print("is_neg_true_var[a]",is_neg_true_var[a])
      print("is_neg_pred_var[a]",is_neg_pred_var[a])
      print("true_var[a]",true_var[a])
      print("pred_var[a]",pred_var[a])
      print("self._true_squared_sum[a]",self._true_squared_sum[a])
      print("self._pred_squared_sum[a]",self._pred_squared_sum[a])
      print("self._count * tf.math.square(true_mean)[a]",(self._count * tf.math.square(true_mean))[a])
      # print("self._count * tf.math.square(true_mean)[a]",self._count * tf.math.square(true_mean)[a])
      print("self._count * tf.math.square(pred_mean)[a]",(self._count * tf.math.square(pred_mean))[a])
      print("self._count[a]",self._count[a])
      print("self._true_sum[a]",self._true_sum[a])
      print("self._pred_sum[a]",self._pred_sum[a])
      file_name=self.NaNdir+'/debug_pickle'
      with open(file_name, 'ab') as f:
        pickle.dump(["1true_mean,2pred_mean,3covariance,4true_var,5pred_var,6tp_var,7correlation,8a,9tf.math.is_nan(correlation)[a],10tf.math.is_nan(tp_var)[a],11tf.math.is_nan(covariance)[a],12is_neg_true_var[a],13is_neg_pred_var[a],14self._true_squared_sum[a],15self._pred_squared_sum[a],16self._count * tf.math.square(true_mean)[a],17self._count * tf.math.square(pred_mean)[a],18self._count[a],19self._true_sum[a],20self._pred_sum[a],21self._product_sum,22self._true_sum,23self._true_squared_sum,24self._pred_sum,25self._pred_squared_sum",
        true_mean,pred_mean,covariance,true_var,pred_var,tp_var,correlation,a,
        tf.math.is_nan(correlation)[a],tf.math.is_nan(tp_var)[a],tf.math.is_nan(covariance)[a],
        is_neg_true_var[a],is_neg_pred_var[a],self._true_squared_sum[a],self._pred_squared_sum[a],
        (self._count * tf.math.square(true_mean)[a]),(self._count * tf.math.square(pred_mean)[a]),
        self._count[a],self._true_sum[a],self._pred_sum[a],self._product_sum,self._true_sum,self._true_squared_sum,
        self._pred_sum,self._pred_squared_sum
        ], f)

      print("")
    
    return correlation


class R2(CorrelationStats):
  """R-squared  (fraction of explained variance)."""
  def __init__(self, reduce_axis=None, name='R2'):
    """R-squared metric.

    Args:
      reduce_axis: Specifies over which axis to compute the correlation.
      name: Metric name.
    """
    super(R2, self).__init__(reduce_axis=reduce_axis,
                             name=name)

  def result(self):
    true_mean = self._true_sum / self._count
    total = self._true_squared_sum - self._count * tf.math.square(true_mean)
    residuals = (self._pred_squared_sum - 2 * self._product_sum
                 + self._true_squared_sum)

    return tf.ones_like(residuals) - residuals / total


class MetricDict:
  def __init__(self, metrics):
    self._metrics = metrics

  def update_state(self, y_true, y_pred):
    
    for k, metric in self._metrics.items():
      metric.update_state(y_true, y_pred)

  def result(self):
    return {k: metric.result() for k, metric in self._metrics.items()}

#def evaluate_model(model, dataset, head, max_steps=None):
# def evaluate_model(model, dataset, max_steps=None):
  
#   metric = MetricDict({'PearsonR': PearsonR(reduce_axis=(0,1))})
#   @tf.function
#   def predict(x):
    
#     x = torch.tensor(x,dtype=torch.long)
#     y = model(x)

#     return y#model(x, is_training=False)#[head]

#   for i, batch in tqdm(enumerate(dataset)):
#     if max_steps is not None and i > max_steps:
#       break
#     # metric.update_state(batch['target'], predict(batch['sequence']))
    
#     metric.update_state(batch[1], predict(batch[0]))
    
#   return metric.result()
