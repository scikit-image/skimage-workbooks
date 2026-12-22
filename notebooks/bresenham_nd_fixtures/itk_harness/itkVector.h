// Minimal stand-ins for the ITK types that itkBresenhamLine.{h,hxx} (v5.4.0)
// use. Arithmetic follows ITK v5.4.0: itkVector.hxx (GetSquaredNorm, GetNorm,
// Normalize, with RealValueType = double for float), itkPoint (operator-),
// itkIndex / itkOffset (aggregates of long).
#pragma once
#include <cmath>
#include <limits>
#define ITK_TEMPLATE_EXPORT
namespace itk
{
using IndexValueType = long;
using OffsetValueType = long;
using IdentifierType = unsigned long;

template <typename T, unsigned int N>
struct Vector
{
  T m_InternalArray[N];
  using RealValueType = double; // NumericTraits<float>::RealType
  T & operator[](unsigned int i) { return m_InternalArray[i]; }
  const T & operator[](unsigned int i) const { return m_InternalArray[i]; }
  RealValueType GetSquaredNorm() const
  {
    double sum = T{}; // NumericTraits<double>::AccumulateType
    for (unsigned int i = 0; i < N; ++i)
    {
      const RealValueType value = (*this)[i];
      sum += value * value;
    }
    return sum;
  }
  RealValueType GetNorm() const
  {
    return RealValueType(std::sqrt(static_cast<double>(this->GetSquaredNorm())));
  }
  RealValueType Normalize()
  {
    const RealValueType norm = this->GetNorm();
    if (norm < std::numeric_limits<RealValueType>::epsilon())
    {
      return norm;
    }
    const RealValueType inversedNorm = 1.0 / norm;
    for (unsigned int i = 0; i < N; ++i)
    {
      (*this)[i] = static_cast<T>(static_cast<RealValueType>((*this)[i] * inversedNorm));
    }
    return norm;
  }
};

template <unsigned int N>
struct Offset
{
  OffsetValueType m_InternalArray[N];
  OffsetValueType & operator[](unsigned int i) { return m_InternalArray[i]; }
  const OffsetValueType & operator[](unsigned int i) const { return m_InternalArray[i]; }
};

template <unsigned int N>
struct Index
{
  IndexValueType m_InternalArray[N];
  IndexValueType & operator[](unsigned int i) { return m_InternalArray[i]; }
  const IndexValueType & operator[](unsigned int i) const { return m_InternalArray[i]; }
  void Fill(IndexValueType value)
  {
    for (unsigned int i = 0; i < N; ++i) m_InternalArray[i] = value;
  }
  Offset<N> operator-(const Index & other) const
  {
    Offset<N> out;
    for (unsigned int i = 0; i < N; ++i) out[i] = m_InternalArray[i] - other[i];
    return out;
  }
  Index operator+(const Offset<N> & offset) const
  {
    Index out;
    for (unsigned int i = 0; i < N; ++i) out[i] = m_InternalArray[i] + offset[i];
    return out;
  }
  bool operator==(const Index & other) const
  {
    for (unsigned int i = 0; i < N; ++i)
      if (m_InternalArray[i] != other[i]) return false;
    return true;
  }
};

template <typename T, unsigned int N>
struct Point
{
  T m_InternalArray[N];
  T & operator[](unsigned int i) { return m_InternalArray[i]; }
  const T & operator[](unsigned int i) const { return m_InternalArray[i]; }
  Vector<T, N> operator-(const Point & other) const
  {
    Vector<T, N> out;
    for (unsigned int i = 0; i < N; ++i) out[i] = (*this)[i] - other[i];
    return out;
  }
};

namespace Math
{
template <typename T>
inline T abs(T x) { return x < 0 ? -x : x; }
} // namespace Math
} // namespace itk
