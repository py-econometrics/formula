use rmp_serde::{decode, encode};
use serde::Serialize;
use serde::de::DeserializeOwned;

pub(crate) trait Definition<S> {
    type Input: ?Sized;
    type Output;
    type Error;

    fn fit(&self, input: &Self::Input) -> Result<S, Self::Error>;

    fn validate(&self, state: &S, input: &Self::Input) -> Result<(), Self::Error>;

    fn transform(&self, state: &S, input: &Self::Input) -> Result<Self::Output, Self::Error>;

    fn fit_transform(&self, input: &Self::Input) -> Result<(S, Self::Output), Self::Error> {
        let state = self.fit(input)?;
        let output = self.transform(&state, input)?;
        Ok((state, output))
    }
}

impl<D: Definition<S>, S> Fitted<D, S> {
    pub(crate) fn fit_transform(
        definition: D,
        input: &D::Input,
    ) -> Result<(Self, D::Output), D::Error> {
        let (state, output) = definition.fit_transform(input)?;
        Ok((Self { definition, state }, output))
    }

    pub(crate) fn transform(&self, input: &D::Input) -> Result<D::Output, D::Error> {
        self.definition.validate(&self.state, input)?;
        self.definition.transform(&self.state, input)
    }
}

impl<D: Definition<S> + Clone, S> Fit<D, S> {
    pub(crate) fn fit_transform(&self, input: &D::Input) -> Result<(Self, D::Output), D::Error> {
        let (fitted, output) = Fitted::fit_transform(self.definition().clone(), input)?;
        Ok((Self::Fitted(fitted), output))
    }
}

impl<D: Clone, S: Serialize + DeserializeOwned> Fit<D, S> {
    pub(crate) fn save(&self, output: &mut Vec<u8>) -> Result<(), encode::Error> {
        let state = self.state().expect("only fitted states are saved");
        encode::write(output, state)
    }

    pub(crate) fn restore(&self, input: &mut &[u8]) -> Result<Self, decode::Error> {
        Ok(Self::Fitted(Fitted {
            definition: self.definition().clone(),
            state: decode::from_read(input)?,
        }))
    }
}

impl<D: Definition<S>, S> Fit<D, S> {
    pub(crate) fn transform(&self, input: &D::Input) -> Result<D::Output, FitError<D::Error>> {
        match self {
            Self::Unfitted(_) => Err(FitError::NotFitted),
            Self::Fitted(fitted) => fitted.transform(input).map_err(FitError::Transform),
        }
    }
}

#[derive(Debug)]
pub enum FitError<E> {
    NotFitted,
    Transform(E),
}

#[derive(Debug)]
pub(crate) enum Fit<D, S> {
    Unfitted(D),
    Fitted(Fitted<D, S>),
}

#[derive(Debug)]
pub(crate) struct Fitted<D, S> {
    pub(crate) definition: D,
    pub(crate) state: S,
}

impl<D, S> Fit<D, S> {
    pub(crate) fn definition(&self) -> &D {
        match self {
            Self::Unfitted(definition) => definition,
            Self::Fitted(fitted) => &fitted.definition,
        }
    }

    pub(crate) fn state(&self) -> Option<&S> {
        match self {
            Self::Unfitted(_) => None,
            Self::Fitted(fitted) => Some(&fitted.state),
        }
    }
}

// Fitted state does not affect structural identity.
impl<D: PartialEq, S> PartialEq for Fit<D, S> {
    fn eq(&self, other: &Self) -> bool {
        self.definition() == other.definition()
    }
}

impl<E: std::fmt::Display> std::fmt::Display for FitError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFitted => f.write_str("cannot transform before fitting"),
            Self::Transform(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error> std::error::Error for FitError<E> {}
